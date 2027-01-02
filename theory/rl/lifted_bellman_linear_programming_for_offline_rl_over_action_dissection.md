# 面向动作块的提升 Bellman 线性规划：VLA 的离线 RL Critic、Steering 与策略提取 (Lifted Bellman Linear Programming for Offline RL over Action Chunks: Steering and Policy Extraction for VLA Models)

> ⚙️ 本文由 Moltbot 自动生成 | 2027-01-02
>
> **论文**: Lifted Bellman Linear Programming for Offline RL over Action Chunks: Steering and Policy Extraction for VLA Models
> **链接**: https://arxiv.org/abs/2611.39337
> **核心定位**: 把 LBLP 放到 action chunk 的 macro MDP 上，用 method of multipliers 学一个单 Q/V critic；同一 critic 可用于测试时 fence selection steering、跨策略候选池排序，以及 advantage-weighted flow-matching 策略提取。
>
> **来源说明**: 本文依据提供的 arXiv:2611.39337v2 HTML 正文，页面标注 31 Dec 2026、cs.LG。候选摘要片段在 “formulate the Lifted Bellman Linear Program (LBLP) on t” 处截断；正文用于核验，不用截断摘要补写主张。未提供可核验官方 PDF，因此不把候选摘要当作正文替代。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | CAL-LBLP 以线性规划式 critic 替代 TD critic；在 RoboCasa365 Atomic-Seen 上把 π0.5 从 49.7% 提到 59.2%，把 GR00T N1.5 从 71.1% 提到 73.9%，policy ensemble 达 75.8%，接近 oracle 76.1%（论文 Table 1）。 |
| 适合精读 | 如果你做 VLA 测试时 steering、chunk-level offline RL critic、跨策略候选排序或 advantage-weighted 策略提取，重点看 §4.1–4.5、§5.1–5.6 与 Appendix H。 |
| 可以跳过 | 如果你只关心 online policy gradient、无 action chunk 的单步控制，或需要多任务真实机器人泛化证据，这篇距离中等。 |
| 落地可行性 | 中：仿真收益清楚，但 critic 训练、每步 N 个候选评分与真实机器人延迟约束都需要工程处理。 |
| 主要风险 | 论文报告的是单一训练 seed；steering 依赖候选多样性，真实机器人只测一个任务；fence selection 是启发式 OOD 过滤，不是形式保证。 |

💡 **X-Ray 开场**  
这篇论文问的是：VLA 已经能采样多个未来动作块，能不能用一个离线 critic 在测试时挑更好的块，同时避免 TD critic 的目标网络、Q ensemble 和自举不稳定？作者的答案是：把 Bellman 最优性写成数据对上的线性不等式，在 action chunk 的 macro MDP 上解出 Q/V，再用候选值的上 Tukey fence 过滤异常高估，最后选剩余最高分块。对 VLA 研究者而言，这意味着 critic 可以独立于策略训练，甚至能同时给 π0.5 和 GR00T N1.5 的候选块打分，或把优势分数回灌到 flow-matching 损失中。

📍 **研究全景时间线**

```
[2003] LP 近似动态规划（de Farias & Van Roy）
   → [2024] V-GPS：用离线 TD critic 重排动作
   → [2025] DEAS：action-chunk 级 TD critic
   → [2026] LBLP / AL-LBLP：线性规划 + method of multipliers
   → [2026-12 v2] 本文 CAL-LBLP：macro MDP 上的 chunk LBLP
     当前位置：把 LP critic 推进到 VLA action chunk；局限是真实机器人单任务、候选多样性依赖与单 seed 证据
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入/输出 | 时序与频率 | 训练/推理归属 |
|------|-----------|------------|---------------|
| 离线 macro 数据 D_h | 窗口包含 s_t、chunk c_t=a_{t:t+h}、chunk return R^h_t、macro mask M_{t:t+h}、下一状态 s_{t+h} | 论文定义为每个时间步一个窗口；实现中每 5 步开一个窗口（h=10 的一半） | 默认来自 π0.5 的 300 条/task rollouts，失败也保留；训练 critic 时不查询策略 |
| CAL-LBLP critic | 输入当前步三相机图像、指令、state token、候选 chunk 动作 token；输出 Q(s,c) 与 V(s) | 训练 20,000 steps、batch 256；测试时每个决策给 N 个候选块打分 | Q/V 共享 Cosmos-Reason2-2B 前缀；vision encoder 与 layers 1–14 冻结，layers 15–18 微调；无 target network、无 Q ensemble |
| 冻结 VLA 策略 | π0.5 与 GR00T N1.5 均输出动作块；critic 只评每个候选块的前 h 个动作 | 主实验两者每 h=10 步查询一次；策略可预测更长 H≥h，但执行选中的前 h 步 | 策略保持冻结；critic 与策略解耦，候选池可来自不同策略 |
| Steering | N=16 个候选块；fence selection 后取最高分 | 测试时每个决策执行一次选择 | 推理成本随 N 增长；真实机器人因延迟用 N=8 |
| Policy extraction AW | 用 critic 预计算 A=Q−V，得到每块权重 w；加权 flow-matching loss 微调 VLA | 10,000 steps、batch 256；数据打分一次后训练 | 默认微调 π0.5 的 action expert；测试时不需要 critic |

> **历史帧与未来预测帧要分开**：critic 的观测输入是当前步已观测的三相机图像、指令和 state；候选 chunk 是未来动作序列，不是历史上下文。论文没有提出独立的历史记忆或 recurrent memory 模块；K_h 是 critic 对未来 chunk 的 rollout 视野，不是记忆窗口。

### 1.2 关键机制 (Key Mechanism)

- **Macro MDP**：把一个 h 步动作块 c 当作 macro action，折扣为 γ_h=γ^h。数据窗口从每个时刻 t（实现中每 5 步）取 s_t、c_t、R^h_t、mask、s_{t+h}，连续窗口会重叠。
- **LBLP 的线性规划形式**：Bellman 不等式、epigraph 不等式 Q≤V、以及 K_h-chunk rollout 行都只落在数据对上；在 Assumption 4.2 的确定性经验转移下，唯一解是 in-support optimal pair（论文 Proposition 4.3）。
- **CAL-LBLP 求解**：用 method of multipliers 训练 Q_θ 与 V_φ；三个标量乘子 μ^B、μ^E、μ^K；K_h rollout 目标 ŷ 通过 stop-gradient 固定，避免 TD 式移动目标；无 target network、无 Q ensemble。
- **Fence selection**：对当前 N 个候选 Q 值取四分位数，剔除高于上 Tukey fence 的候选，再在剩余中取最大；只使用当前决策的 N 个值，不需要密度模型、ensemble 或策略内部特征。
- **AW 策略提取**：对每个数据块计算 A(s,c)=Q−V，按任务标准化后做指数加权并截断到 w_max=20，权重均值归一为 1；只加权 flow-matching loss，不把 critic 梯度反传到策略。

⚡ **Eureka Moment**：把 Bellman 最优性从“回归到自举目标”改写为“数据对上的线性规划”，并在 action chunk 的 macro MDP 上求解；这样 critic 不需要 target network 和 Q ensemble，而 OOD 候选块的高估再用候选值分布的上 fence 做一次性过滤。

### 1.3 信息流/架构图 (Flow / Diagram)

```
当前观测：3 相机图像 + 指令 + state
        │
        ├── π0.5 ──┐
        │          ├── 采样 N 个未来 chunk（动作块）
        └── GR00T ─┘          │
                              ▼
                 CAL-LBLP：Q(s, c[0:h]) 打分
                              │
                     上 Tukey fence 过滤
                              │
                     选剩余最高分 chunk
                              │
                     执行其前 h 步，再查询策略

离线数据 D_h ──训练一次──▶ CAL-LBLP
                              │
                     A = Q(s,c) − V(s)
                              │
                     加权 flow-matching loss
                              ▼
                     微调后的 VLA 策略
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```
macro LBLP：在数据窗口上最小化 ω_Q Q + ω_V V，使 Bellman、epigraph 与 K_h-chunk rollout 行均 ≤ 0
```

**目标与约束**：

```
min_{Q,V}  E_{D_h}[ ω_Q Q(s_t,c_t) + ω_V V(s_t) ]

s.t.  g_B(t)  = R^h_t + γ_h M_{t:t+h} V(s_{t+h}) − Q(s_t,c_t) ≤ 0
      g_E(t)  = Q(s_t,c_t) − V(s_t) ≤ 0
      g_KQ(t) = ŷ_{K_h}(t) − Q(s_t,c_t) ≤ 0
      g_KV(t) = ŷ_{K_h}(t) − V(s_t) ≤ 0
```

其中 K_h-chunk rollout 返回为：

```
ŷ_{K_h}(t)
= Σ_{j<K_h} γ_h^j M_{t:t+jh} R^h_{t+jh}
  + γ_h^{K_h} M_{t:t+hK_h} V(s_{t+hK_h})
```

**变量说明**：

| 符号 | 含义 |
|------|------|
| h | 一个 action chunk 的步数；主实验 h=10 |
| K_h | rollout 包含的 chunk 数；主实验 K_h=5 |
| γ_h | 每个 chunk 的折扣，γ_h=γ^h；主实验 γ_h=0.990，γ=0.999/步 |
| c_t | 从状态 s_t 开始的 h 步动作块 a_{t:t+h} |
| R^h_t | 该 chunk 的折扣回报 |
| M_{t:t+h} | macro mask；chunk 内终止则为 0 |
| ω_Q, ω_V | 目标权重；默认 0.1 与 0.05 |

**增广拉格朗日训练目标**：

```
L_ρ = E_D[
  ω_Q Q_θ + ω_V V_φ
  + Σ_F (1/(2ρ)) ( [μ^F + ρ y^F]_+^2 − (μ^F)^2 )
]
```

违反约束的行以 `[μ^F + ρ y^F]_+` 加权；两个 K 行共享一个乘子，因此共有三个标量乘子。乘子与 ŷ 都做 stop-gradient。

**Fence selection**：

```
F = P75 + k (P75 − P25)
j* = argmax_{j: q_j ≤ F} q_j
```

默认 k=0.5。若没有值超过 fence，则退化为 argmax。

**AW 权重**：

```
A(s,c) = Q_θ(s,c) − V_φ(s)

w(s,c) =
  min( exp((A(s,c) − μ_k)/σ_k), w_max )
  ÷ mean_j min( exp((A_j − μ_{k_j})/σ_{k_j}), w_max )
```

默认 w_max=20；μ_k、σ_k 是该任务数据上的均值和标准差；分母让全数据平均权重为 1。策略最小化 `E[w(s,c) L_FM(s,c)]`。

**直觉**：LBLP 不在训练中评估策略，也不采样未见动作；K_h 行把值传播 K_h 个 chunk 一步，减少逐时间步自举的误差累积。注意 K_h=5、h=10 时，rollout 从当前参考 t 到终点约是 50 步；这是未来回报视野，不是历史上下文长度。Composite-Seen 实验把 K_h 拉到 50 chunks（约 500 步），LIBERO 则用 h=5、K_h=2（约 10 步），说明该窗口随任务长度变化，并非所有实验共有的“记忆窗口”。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> **以下为假设例子，用于验算机制，不是论文实验数据。**

假设当前有 N=16 个候选 chunk 的 critic 分值，排序后为：

```
0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20,
0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.80
```

按常见中位数分位数法，P25=0.165，P75=0.245。取论文默认 k=0.5：

```
F = 0.245 + 0.5 × (0.245 − 0.165) = 0.285
```

因此 0.80 被 fence 剔除，剩余最大值为 0.27，选择 0.27 对应的 chunk。若直接 argmax，会选 0.80；论文的解释是，这种远高于其余候选的值更可能是 OOD 高估。验算表明：fence 只删除当前决策中的异常高值，不改变其他候选的相对排序；当最大值未超过 F 时，结果与 argmax 相同。

再验算 rollout 视野：主实验 h=10、K_h=5，则 γ_h^K_h=0.990^5≈0.951，终点距当前参考约为 h×K_h=50 步。这里不能把“50 步”写成历史记忆窗口，也不能把 h=10 当作所有实验共有的步长；Composite-Seen 用 K_h=50，LIBERO 用 h=5、K_h=2，真实机器人用 h=20、K_h=5。

AW 小验算：假设某任务两块的优势为 A1=2、A2=−1，任务均值 μ=0.5、σ=1，w_max=20，则未归一化权重为 exp(1.5)≈4.48 与 exp(−1.5)≈0.223；两项均值为 2.3515，归一化后权重约为 1.90 与 0.095，平均为 1。优势高的块获得更大 flow-matching 权重，但不会超过截断上限。

## 4. 工程视角 (Engineering View)

- **训练成本与结构**：critic 默认 20,000 steps、batch 256；Q/V 共享一个 2B 级 vision-language backbone，只微调 layers 15–18（201M 参数），新加的 state/action token 与线性头用较大学习率。没有 target network 和 Q ensemble，减少了一组模型维护与同步开销。
- **推理延迟**：steering 每个决策要采样并评分 N 个 chunk；主实验 N=16。真实机器人异步执行时，评分 16 个候选延迟过高，改为 N=8；新 chunk 约 7 步后接管。论文说明这属于实时 chunking 的工程折中。
- **策略提取成本**：论文 Table 2 报告 AW 训练约 21 GPU-hours，FQL 46，GRPO-AW 178，OGPO 421。AW 还需要一次性给全部数据打分，论文说 3.8M states 约 13 GPU-hours，未计入训练成本；即便计入，作者称仍比 OGPO 快 10 倍以上。
- **候选数不是越多越好**：π0.5 在 N=4 已有 57.2%，N=16 为 59.2%，N=64 回落到 56.1%；policy ensemble 在 N=16 最好 75.8%，N=32/64 反而下降。工程上应把 N 当作延迟与选择质量的超参数，而不是单调增益旋钮。
- **Fence 因子敏感性**：π0.5 在 k=0.25/0.5/1 时为 58.1/59.2/57.5；policy ensemble 为 72.5/75.8/67.8。k 越大，删除越少，k→∞ 退化为 argmax；论文默认 k=0.5。
- **记忆/上下文边界**：critic 输入是当前观测与候选未来动作，不维护跨决策的历史记忆；连续 chunk 的预测区间不能直接当作历史上下文。部署时要单独设计历史观测、状态估计和动作平滑，不能把 K_h 误认为 memory window。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与 critic 初始化

- 冻结策略是 π0.5 的 RoboCasa365 checkpoint 与 benchmark 发布的 GR00T N1.5 checkpoint；两者都被查询用于测试时候选生成，但 critic 训练默认只使用 π0.5 rollouts。
- critic backbone 为 Cosmos-Reason2-2B：vision encoder 与 language layers 1–14 冻结，layers 15–18 微调，18 层以上不用；Q/V 共享前缀与 state token，但 action/Q token 不关注 V token。Q 与 V 各用一个小型线性头。
- 这属于“预训练 VLM backbone + 新动作/状态 token + 线性 Q/V 头”的架构，不是从头训练一个 VLA critic。

### 5.2 仿真主实验：RoboCasa365 Atomic-Seen

- 18 个 Atomic-Seen 任务，每个任务 20 个场景，共 360 个评测场景；同一配置使用相同场景。
- critic 训练数据：每个任务 300 条 π0.5 rollouts，失败也保留；论文报告 5,400 episodes、569,007 windows；训练场景与评测场景不重叠。实现中每 5 步开一个窗口，而定义中写每个时间步一个窗口，二者需区分。
- 奖励：每步 −1，成功为 0；失败在时间上限处以 −1/(1−γ)=−1000 结束并 mask 0。
- 默认 critic：h=10、K_h=5、γ_h=0.990、ρ=0.05、ω_Q=0.1、ω_V=0.05；20,000 steps、batch 256。测试时 N=16、fence k=0.5。论文明确报告每个 critic（包括自己的）只训练一个 seed。
- 结果（论文 Table 1）：π0.5 单独 49.7%，+CAL-LBLP 59.2%；GR00T N1.5 单独 71.1%，+CAL-LBLP 73.9%；DEAS 同架构/数据/选择为 50.8% 与 73.6%。policy ensemble 为 75.8%，oracle 为 76.1%，DEAS ensemble 为 68.1%。DEAS 原始架构对 π0.5 只有 36.9%。

### 5.3 Composite-Seen 与其他仿真基准

- Composite-Seen：16 个长任务、每任务 20 场景，共 320 场景；critic 用 GR00T rollouts 训练。默认 K_h=5 时 GR00T 仍为 42.5%，K_h=50、γ_h=0.999 时升到 47.2%；DEAS 为 39.7%（论文 Table 12）。这说明长任务需要更长 rollout 视野。
- RoboTwin 2.0：Aloha-AgileX、clean 设置、27 个 π0.5 低于 90% 的任务、每任务 20 seeds、共 540 episodes。π0.5 单独 63.7%；CAL-LBLP+fence 65.4%，DEAS 同架构 65.9%；CAL-LBLP+argmax 66.9%。作者归因于候选块高度相似：16 个 chunk 与均值的中位差仅 0.0012（关节目标/步），best-of-N 可选空间小。
- LIBERO：4 个 suite、每 suite 10 任务、每 suite 500 episodes；π0.5 只用每任务 5 条示范微调，执行 h=5，critic 用每任务 100 条 rollouts，K_h=2、γ_h=0.975。CAL-LBLP 平均 90.1%，π0.5 单独 87.3%；但 DEAS 用本文架构和预算达到 92.1%，高于 CAL-LBLP（Table 16）。这说明线性规划 critic 并非在所有基准、所有架构条件下都优于 TD 基线。

### 5.4 真实机器人设置

- 平台：SO-101 单臂，任务是把面包放入篮子，5 个拾取位置，每次 trial 40 秒内成功；共 50 trials。
- 策略：π0.5 先在 50 条遥操作示范上微调（每位置 10 条，32,984 frames、30 Hz、约 18 分钟），5,000 steps、batch 256、lr 2.5×10^-5。随后采集 50 条 rollouts（39 成功、11 失败，41,616 frames）训练 critic；critic 不用示范，只在这 50 条 rollouts 上训练 10,000 steps、batch 256，h=20、γ_h=0.990、K_h=5。
- AW 在 39 条成功 rollouts（28,449 frames）上微调 action expert 5,000 steps、batch 256。
- 推理：单张 RTX 5090、异步 30 Hz、real-time chunking；新 chunk 约 6 步后接管、执行 15 步，因此 h=20 以覆盖已提交的前段；steering 用 N=8，约 7 步后接管。
- 结果（Table 3/14）：π0.5 单独 78%，steering 90%，AW 84%。论文报告 steering 与 AW 都改善最差的两个拾取位置；但真实机器人只覆盖这一任务。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么**：

- 用单一离线 critic 给冻结 VLA 的多个候选 chunk 排序；不需要训练策略，也不需要访问策略内部特征。
- 同一 critic 可把 π0.5 与 GR00T N1.5 的候选块混在一起排序；论文实测平均 75.8%，高于任一单策略，但并未在每个任务上都优于更好的单策略。
- 把优势分数回灌 flow-matching loss，得到测试时不需要 critic 的微调策略；AW 在成功 rollouts 上把 π0.5 从 49.7% 提到 55.8%，接近 OGPO 的 53.9%，训练成本更低。
- 能利用失败数据；critic 训练不查询策略，因此数据可来自不同行为策略。

**不能做什么或证据不足**：

- Steering 只能在策略提出的 N 个块中选；当候选几乎相同，如论文报告的 RoboTwin 2.0，增益只有约 2–3 点。
- 每个决策要采样与评分 N 个块，增加延迟；真实机器人被迫从 N=16 降到 N=8。
- 长任务需要更长 K_h；Composite-Seen 上默认 K_h=5 完全没有提升，K_h=50 才到 47.2%。
- Policy ensemble 任务级不稳定：论文说在 18 个任务中高于更好单策略 8 个、持平 3 个、低于 7 个；平均提升不等于逐任务可靠。
- 作者主张 fence 能缓解 OOD 高估，但这是基于候选值分布的启发式过滤，不是形式保证；若异常候选不“突出”，或候选分布本身偏移，过滤可能失效。
- 真实机器人只测一个任务、50 trials；主仿真每个 critic 只报告一个训练 seed。外部复现仍需验证稳定性。

### 6.1 隐含假设 (Hidden Assumptions)

1. **确定性经验转移**：Proposition 4.3 依赖 Assumption 4.2，即每个 (s,c) 在数据中只有一个观测下一状态；作者说图像观测下状态不重复时成立。若状态重复或随机转移明显，in-support MDP 的唯一性论证需要重新检查。
2. **窗口覆盖**：理论定义每个时间步都有窗口；实现为了控制数据量每 5 步开窗口。K_h 行的链式证明依赖 t、t+h、… 的窗口都在数据中，实际实现需要确认这种抽样不破坏覆盖。
3. **critic 数据分布要覆盖弱策略**：默认只用 π0.5 rollouts 训练，却能提升 GR00T N1.5；但反过来用 GR00T rollouts 训练会降低 π0.5（论文 Table 10）。作者认为数据应覆盖更弱、更多样的策略；这不是无条件的跨策略泛化。
4. **标量乘子近似逐行 KKT**：固定点证明针对“每行一个乘子”的凸情形；实际是三个标量乘子，属于近似，不能把理论唯一性直接等同于神经网络训练结果。
5. **奖励与成功定义**：主实验以每步 −1、成功 0、失败 −1000 塑形；不同任务的时限和成功判定会影响 Q 的尺度与 AW 归一化，跨域迁移需重新校准。
6. **候选值四分位数的统计意义**：N=16 时四分位数只是小样本稳健统计；fence 的效果依赖候选值分布，论文也显示 policy ensemble 对 k 更敏感。

## 7. 与相关工作对比 (Comparison)

| 方法 | 关注点 | Critic/训练方式 | 适用场景 | 论文中的关键数字或条件 |
|------|--------|-----------------|----------|------------------------|
| V-GPS | 测试时重排动作 | 单步 Q，离线 TD | 通用策略 steering | 论文作为背景；未在本文主表直接对比 |
| DEAS | action-chunk 级测试时选择 | TD、target network、两个 Q head、distributional loss | best-of-N steering | 同架构/数据/选择：π0.5 50.8%、GR00T 73.6%、ensemble 68.1%；原始架构 π0.5 36.9% |
| CAL-LBLP（本文） | chunk-level 离线 critic | macro LBLP + method of multipliers；单 Q/V、无 target/ensemble | steering、policy ensemble、策略提取 | π0.5 59.2%、GR00T 73.9%、ensemble 75.8%；Composite K_h=50 时 47.2% |
| FQL | 用 critic 梯度训练一步策略 | critic 梯度反传到策略，带蒸馏系数 α | 策略提取 | 全 rollouts 50.0%，成功 rollouts 47.8%；论文认为强 critic 项导致 OOD 高估 |
| OGPO | 用 critic 作为奖励做策略梯度 | 离线使用 policy gradient；需采样与评分 | 策略提取 | 53.9%，约 421 GPU-hours；论文说约比 AW 慢 20 倍 |
| AW（本文） | advantage-weighted flow-matching | critic 只预打分一次，加权 flow-matching loss | 策略提取 | 成功 rollouts 55.8%，约 21 GPU-hours；不含 13 GPU-hours 数据打分 |
| GRPO-AW（本文） | 组相对优势加权 | 每状态采样 16 块并按组内 Q 标准化 | 策略提取变体 | 全 rollouts 57.2%，约 178 GPU-hours；论文说约 8 倍于 AW |

**面试 Tip**：被问“为什么不用 TD 而用线性规划”时，答：本文把 Bellman 最优性写成数据对上的线性不等式，并在 action chunk 的 macro MDP 上解 Q/V，所以不需要 target network 和 Q ensemble；代价是仍需用 fence 过滤候选 OOD 高估，而且长任务要调 K_h，真实部署还要处理 N 个候选的评分延迟。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 VLA 测试时 steering / best-of-N 的研究者；研究 chunk-level offline RL critic 的人；想把离线 critic 用于 flow-matching 策略提取的工程师。
- **建议章节路径**：先读 §4.1–4.2 与公式 (5)–(7)，抓住 macro LBLP 与 CAL-LBLP；再看 §4.4 的 fence selection 与 §4.5 的 AW；随后读 §5.1–5.6 和 Appendix H 的消融；理论细节可回看 Appendix A 的 Proposition 4.3 与固定点证明。
- **不值得精读的理由**：如果你只关心 online RL、无需 action chunk，或需要多任务真实机器人泛化证据，本文的真实机器人只覆盖一个任务，读摘要与主表即可。

---

[← Back to Theory](./README.md)

关键引用：[论文全文](https://arxiv.org/html/2611.39337)。本文只使用该论文链接；未提供代码仓库信息。