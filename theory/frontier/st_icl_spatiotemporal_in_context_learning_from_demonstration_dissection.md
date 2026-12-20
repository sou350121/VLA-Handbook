# ST-ICL：从单条示教做时空 In-Context 学习 (ST-ICL: Spatiotemporal In-Context Learning from Demonstrations for Robotic Manipulation)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-20
>
> **论文**: ST-ICL: Spatiotemporal In-Context Learning from Demonstrations for Robotic Manipulation
> **链接**: https://arxiv.org/abs/2612.28200
> **正文依据**: https://arxiv.org/html/2612.28200
> **核心定位**: 给机器人一条新任务示教，不更新参数，让策略在执行中按“当前阶段”检索示教片段、按“运动区域”压缩示教图像，从而做单示教 in-context 操作适配。

> 说明：依据 arXiv:2612.28200v1 的 HTML 正文；来源中的 candidate abstract_snippet 在 “approa” 处截断，本文未用该摘要片段补写正文主张。以下数字均取自论文正文与表 I–IV。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|---|---|
| 核心结论 | ST-ICL 用 Temporal Alignment 与 Motion-Guided Perception 两个训练期辅助目标，监督策略“看示教的哪一段、看图像的哪些区域”；在 RoboCasa-ICL 未见任务上平均成功率 28.9%，高于最强基线 21.6%。 |
| 适合精读 | 如果你在做单示教适配、demo-conditioned VLA、in-context imitation，重点看 §III-C、§III-D 和 §IV-D 消融。 |
| 可以跳过 | 如果你只关心大规模预训练 scaling、机器人基础模型预训练数据配方，这篇距离中等：论文未报告 ST-ICL 的预训练数据规模与来源。 |
| 落地可行性 | 中：推理不需要 alignment matrix 或 optical flow，但训练期需要离线 DINOv3/RAFT 特征与同任务配对示教；论文未报告推理延迟与控制频率。 |
| 主要风险 | 仿真只在 RoboCasa-ICL 上验证，真实机器人只在 Franka Research 3 的固定 overhead 相机、shelf/drawer 六类任务上做 20 trials/task；跨机器人、跨相机、双臂/移动操作未验证。 |

💡 **X-Ray 开场**

这篇论文解决的是：机器人遇到新任务时，能不能不收集新任务数据、不微调，只给一条示教就执行？它的答案是：把示教当作上下文，但关键在于训练策略学会“在对的任务阶段看对的示教片段”，并且“在示教图像里看会动的区域”。对 VLA 研究者意味着：demonstration context 不是简单把示教拼进 prompt，上下文如何组织、注意力如何被监督，本身就是适配能力的一部分。

📍 **研究全景时间线**

仅列来源可确认年份：

```
[2017] one-shot imitation / meta-learning → [2020] RAFT 光流 → [2023] flow matching
→ [2024] RoboCasa → [2026] ST-ICL ← 当前位置
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入/输出 | 时序含义 | 训练/推理差异 | 归属 |
|---|---|---|---|---|
| 示教分块编码 | 单条示教 D 按连续 20 steps 分 chunk；每 chunk 每 view 用 N=4 个 learnable queries 注意该 view 第一帧 patch；三视角得 12 个 visual tokens，robot state 与 action 各投影出 2 个 tokens，共 16 tokens/chunk，按时间顺序拼接 | 20 是示教编码分块长度，不是历史记忆窗口 | 训练与推理都使用示教上下文 | ST-ICL |
| 当前观测与指令 | 当前图像 tokens、编码 instruction 与 robot state 的 prompt tokens，注意示教 tokens | 当前观测条件化到示教上下文 | 推理时执行 | ST-ICL |
| Temporal Alignment | 用同任务另一条示教构造 Soft-DTW 对齐矩阵 p_ik，监督当前图像对示教 chunk 的注意力分布，并加 mass floor | 训练期离线构造；只在训练时使用 | 推理不需要 alignment matrix | ST-ICL 辅助目标 |
| Motion-Guided Perception | RAFT 光流生成二值运动 mask，得到 patch 运动目标 M_j，监督 frame encoder 第一层 cross-attention 的视觉 query 关注运动区域 | 对示教 chunk 内首帧与下一连续帧估流；只在训练时使用 | 推理不需要 optical flow | ST-ICL 辅助目标 |
| Action expert | flow-matching 生成 H=50 steps 的 action chunk | H=50 是动作 chunk 预测长度，不是记忆窗口 | 推理时生成动作 | ST-ICL |

> 逐模型归属：ST-ICL 的上下文是“单条示教分 chunk 后的 tokens”；ContextFlow 在论文相关工作中被描述为把 prompt 压缩成固定数量 context tokens；BPP 的图 3 描述涉及其 temporal tokens；ICRT 论文正文未展开其上下文细节。不要把 ST-ICL 的 20-step chunk、50-step action chunk 写成所有基线共有的记忆窗口。VLA 基线 π0.5、OpenVLA-OFT、GR00T N1.7 的适配方式是 zero-shot 或 fine-tuned，不能与 ICL 方法的测试时单示教条件混同。

### 1.2 关键机制 (Key Mechanism)

- **问题设定**：训练时，每条轨迹配合同任务另一 episode 的示教；测试时给目标任务的单条示教，策略不更新参数，条件化生成动作 chunk。论文式 (1) 写作 A_t ~ π_θ(· | o_t, ℓ, D)，其中 D 是示教的图像、本体状态、动作序列。
- **Temporal Alignment 解决“看哪段”**：执行速度和轨迹长度不同，不能按时间步硬对齐；论文用视觉 DINOv3 特征均值与 gripper mode 构造 cost matrix，再用 Soft-DTW 得到行归一化对齐分布 p_i，作为当前轨迹 chunk i 对示教 chunk k 的注意力目标。
- **Motion-Guided Perception 解决“看哪里”**：示教图像压缩时，静态背景信息多；论文用 RAFT 光流和 0.5 pixels 阈值定位运动区域，让 4 个视觉 query 的注意力更多落在运动区域。
- **推理时撤掉辅助模块**：作者明确说两个辅助目标只在训练使用；推理不需要 alignment matrix 或 optical flow。这里“不需要”是论文设计主张；论文未报告端到端推理延迟，不能直接等同于实时性已被验证。

⚡ **Eureka Moment**：把单条示教变成“时空索引的上下文”——训练时用 Soft-DTW 教注意力按任务阶段对齐，用光流教视觉压缩关注运动区域；推理时两者都撤掉，只留下示教条件。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
单条示教 D
  └─ 按 20 steps 分 chunk
       └─ 每 chunk：三视角首帧 patch → 4 queries/view → 12 visual tokens
                    + robot state tokens(2) + action tokens(2)
                    = 16 tokens/chunk，按时间顺序拼接
                              │
当前观测 o_t + instruction ℓ ─┼─→ prompt/current image tokens attend demo tokens
                              │
                    flow-matching action expert
                              │
                   预测 A_t = (a_t, ..., a_{t+H-1}), H=50

训练期附加：
  Temporal Alignment：DINOv3 视觉距离 + gripper mismatch → Soft-DTW → p_ik
  Motion-Guided Perception：RAFT 光流 → mask → patch motion target M_j
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```text
示教条件策略 = flow-matching 动作生成 + 训练期“阶段注意力对齐” + “运动区域注意力对齐”
```

先给目标：在推理时只靠单条示教 D 预测动作 chunk；训练时额外让当前观测对示教 chunk 的注意力接近 Soft-DTW 对齐分布，让示教帧视觉 query 关注运动 patch。

**问题形式**：

```text
A_t ~ π_θ(· | o_t, ℓ, D)
A_t = (a_t, ..., a_{t+H-1}), H = 50
```

> 时序口径：论文式 (1) 把 chunk 写成 a_t…a_{t+H−1}；这是动作 chunk 的记法，不等于历史上下文或记忆窗口。若实验定义为从当前参考 t 预测 t+1 至 t+H，则终点距当前参考是 H×Δt；均匀取 K 帧时，首末跨度是 (K−1)×Δt。不要把 H=50 或示教 chunk=20 直接当作所有实验共有的记忆窗口。

**Temporal Alignment 对齐矩阵**：

```text
V_ik = (1/N_v) Σ_v (1 − cos(f_iv^traj, f_kv^demo))

g_t ∈ {0,1}，closed=1，open=0
G_ik = gbar_i^traj·(1 − gbar_k^demo) + (1 − gbar_i^traj)·gbar_k^demo

C_ik = β·(V_ik/σ) + (1 − β)·G_ik，β = 0.8
p_ik = S_ik / Σ_j S_ij
```

| 符号 | 含义 |
|---|---|
| V_ik | 轨迹 chunk i 与示教 chunk k 的视觉距离；每 view 用 chunk 内采样帧 DINOv3 特征均值，再对视角平均 |
| G_ik | gripper mode 期望不一致；若任一 chunk 完全位于首次 gripper command 之前，设 G_ik=0 |
| σ | V 的正项中位数 |
| S_ik | Soft-DTW 累积 cost 对 C_ik 的梯度，即路径占用；Soft-DTW 温度 γ=0.2 |
| p_ik | 行归一化后的目标注意力分布 |

**注意力监督损失**：

```text
L_phase = (1/N_l) Σ_{l=1}^{N_l} KL(p_i || q_i^(l))，N_l = 17
L_mass = max(0, ρ − w)^2，ρ = 0.5
```

`q_i^(l)` 是当前图像 tokens 在第 l 层对示教 chunk 的归一化注意力；`w` 是最后被监督层的总示教注意力质量。`L_phase` 只约束“怎么分配”，不保证“有没有看示教”，所以加 `L_mass`。

**Motion-Guided Perception**：

```text
B(x) ∈ {0,1}：RAFT 光流幅值阈值 0.5 pixels 后得到运动 mask
M_j = |P_j|^(-1) Σ_{x∈P_j} B(x)

μ_n = Σ_j α_nj M_j
L_motion = −(1/N) Σ_{n=1}^N log μ_n，N = 4
```

`α_nj` 是 frame encoder 第一层 cross-attention 中视觉 query n 对 patch j 的 attention（heads 平均）；`μ_n` 是落在运动区域的注意力份额。几乎无运动或几乎全运动的帧会被跳过。

**Flow Matching 与总损失**：

```text
A^τ = (1−τ)A + τ ε，ε ~ N(0,I)，τ ∈ [0,1]

L_FM = E || v_θ(A^τ, τ | o_t, ℓ, D) − (ε − A) ||^2

L = L_FM + λ_t (L_phase + L_mass) + λ_s L_motion
λ_t = 10^-4，λ_s = 10^-3
```

直觉：`L_FM` 负责动作生成；`L_phase/L_mass` 负责把当前执行阶段映射到示教片段；`L_motion` 负责让视觉压缩保留交互运动信息。两项辅助损失权重很小，但论文消融显示它们共同贡献明显。

## 3. 带数字走一遍：玩具例子 (Worked Example)

以下为**假设例子，不是论文表中的数值**，用于验算公式口径。

**假设**：控制步长 Δt=0.1 s，当前参考为 t；从示教中均匀取 K=21 帧。则首末跨度为：

```text
(K−1)×Δt = (21−1)×0.1 = 2.0 s
```

若按从当前参考 t 之后预测 t+1 至 t+H，且 H=50，则终点距当前参考：

```text
H×Δt = 50×0.1 = 5.0 s
```

这两个数说明：示教采样跨度与动作 chunk 预测跨度不是同一个概念，不能互相替代成“记忆窗口”。

**再验算一组对齐 cost**：假设 V_ik=0.1，σ=0.1，β=0.8，某 chunk 的 gripper mode 与示教 chunk 均为闭合，故 G_ik=0；则：

```text
C_ik = 0.8×(0.1/0.1) + 0.2×0 = 0.8
```

若两者 gripper mode 相反，G_ik=1：

```text
C_ik = 0.8×1 + 0.2×1 = 1.0
```

假设某行 Soft-DTW 路径占用 S_i=(0.2, 0.3, 0.5)，行和为 1.0，则归一分母：

```text
p_i = (0.2, 0.3, 0.5)
```

**运动损失验算**：假设某 query 在两个 patch 上的 α=(0.6, 0.4)，运动目标 M=(1, 0)，则 μ=0.6×1+0.4×0=0.6；单个 query 的损失为：

```text
−ln(0.6) ≈ 0.5108
```

若 N=4 个 query 都有相同 μ，则 L_motion ≈ 0.5108。该值只说明“注意力落在运动区域的比例越低，损失越大”，不是论文实验值。

## 4. 工程视角 (Engineering View)

- **推理路径更轻**：作者设计是推理不需要离线 alignment matrix 与 RAFT optical flow；但示教仍要被编码成每 chunk 16 个 tokens，并按时间顺序拼接。示教越长、chunk 越多，上下文 token 数越大；论文未给出上下文长度上限或显存曲线。
- **训练期离线成本**：Temporal Alignment 需要 DINOv3 特征、gripper mode、Soft-DTW；Motion-Guided Perception 需要冻结 RAFT 估流。它们都是训练期监督信号，不改变推理接口，但会增加训练前处理与训练计算。
- **动作 chunk 的部署含义**：H=50 是一次生成的动作序列长度；论文没有说明执行时是整段执行还是滚动重规划，也没有报告控制频率。因此不能从 H=50 推出固定 50 步“记忆”，也不能推出固定实时频率。工程落地时必须另行确认 Δt、执行方式和重规划周期。
- **评价口径**：仿真每个任务在 3 个 evaluation seeds 下各评测 30 次，即 90 episodes/task/method；真实机器人每任务 20 trials，共 6 个任务、每策略 120 trials。这里的“30 次/seed”和“20 trials/task”是评测次数，不是训练步数。
- **训练步数而非轮次**：ST-ICL 仿真训练为 20,000 training steps、batch size 32；不是 20,000 epochs。论文给出 AdamW、1,000-step warmup、峰值学习率 2.5×10^-5、cosine decay 到 2.5×10^-6，4×H100。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与开放范围

论文未给出 ST-ICL 的预训练数据来源、规模或权重开放声明；只描述了上述监督训练设置。DINOv3 在 Temporal Alignment 中作为冻结视觉特征，RAFT 在 Motion-Guided Perception 中作为冻结光流模块；这不等同于 ST-ICL 整体预训练配方。论文也未声明代码、数据或模型权重的开放范围，本文不推断其他基线的开放状态。

### 5.2 仿真训练与评测设置

| 项目 | 论文设置 |
|---|---|
| 基准 | RoboCasa-ICL，基于 RoboCasa |
| 训练任务 | 10 个 seen tasks，每任务 50 demonstrations |
| 未见任务 | 20 个，分两组各 10：Group A 为 seen 组件的新组合；Group B 为未见 manipulated object 或未见 placement target |
| 任务构造 | 每个任务在固定工作区内随机化初始摆放，并独立 replay 参考轨迹验证可达目标 |
| 示教使用 | 每任务在评测场景外录 1 条示教；该任务所有评测场景使用同一条示教 |
| ST-ICL 训练 | 每条训练轨迹配同任务另一 episode 的示教；20,000 training steps，batch 32，4×H100 |
| 基线适配 | ICRT、BPP、ContextFlow 只在 10 个 seen tasks 上训练，测试时接收 1 条示教；VLA zero-shot 先训练 10 个 seen tasks 后直接评未见；fine-tuned VLA 在 20,000-step checkpoint 上按 Group A/B 分别继续训练 10,000 steps，每未见任务 50 demonstrations |
| 评测次数 | 每任务 3 个 evaluation seeds，每 seed 30 次，即 90 episodes/task/method；报告 seeds 间 mean ± SD |

> 条件性比较：ST-ICL 在未见任务上是“无任务特定训练 + 单示教”；fine-tuned VLA 是“每个未见任务 50 条示教再训练 10,000 steps”。因此“超过 fine-tuned 基线”必须带着这个数据条件说。

### 5.3 仿真结果

- Seen tasks（表 I）：ST-ICL 平均 52.1 ± 3.3；ContextFlow 42.1 ± 0.8；π0.5 38.2 ± 4.5；BPP 32.7 ± 1.9；GR00T N1.7 24.1 ± 1.1；OpenVLA-OFT 16.3 ± 0.0；ICRT 0.0 ± 0.0。论文报告相对 ContextFlow 高 10.0 个百分点。
- Unseen tasks 总体（表 II）：ST-ICL 28.9 ± 1.3；fine-tuned GR00T N1.7 21.6 ± 2.0；zero-shot π0.5 16.5 ± 1.2；ContextFlow 15.2 ± 0.9；zero-shot GR00T N1.7 6.2 ± 1.3；BPP 3.2 ± 0.9；zero-shot OpenVLA-OFT 1.8 ± 0.0；ICRT 0.0。ST-ICL 相对最强基线高 7.3 个百分点。
- 分组：Group A 中 ST-ICL 27.1 ± 3.2，对 fine-tuned GR00T N1.7 的 25.0 ± 3.2；Group B 中 ST-ICL 30.7 ± 2.3，对 fine-tuned GR00T N1.7 的 18.2 ± 1.0。论文也报告 fine-tuning 并非对所有 VLA 都一致提升：π0.5 在 Group B 从 zero-shot 17.7 降到 fine-tuned 10.1。

### 5.4 消融：辅助目标与示教输入

表 III 报告 20 个未见任务总体：w/o both 23.11 ± 1.86；w/o temporal 24.44 ± 0.10；w/o spatial 24.39 ± 0.10；完整 ST-ICL 28.89 ± 1.26。论文据此主张两个目标互补：单独去掉任一项约降到 24.4，两个都去掉约降到 23.1。表 IV 报告示教输入消融：RGB only 16.72 ± 1.69；+action 21.33 ± 1.30；+proprio 21.61 ± 0.98；完整 28.89 ± 1.26。论文主张 action 与 proprioceptive states 提供视觉之外的互补运动学信息。

### 5.5 真实机器人设置与结果

| 项目 | 设置 |
|---|---|
| 机器人 | Franka Research 3，固定 overhead Stereolabs ZED 2i 相机 |
| 任务族 | shelf 与 drawer；每族只用 1 个任务、50 demonstrations 训练：apple on shelf、lion in drawer |
| 评测 | 2 个 seen tasks + 4 个 unseen tasks（pumpkin、pea pod 放 shelf；tiger、wolf 放 drawer） |
| 对照 | π0.5、GR00T N1.7；ST-ICL 接收被评测任务的 1 条示教作为上下文 |
| 次数 | 每任务 20 trials，共 6 个任务、每策略 120 trials；成功定义为物体完全放到位且夹爪释放 |
| 结果 | 4 个未见任务平均：ST-ICL 65.0%，π0.5 42.5%，GR00T N1.7 25.0%；2 个 seen tasks：ST-ICL 77.5%，π0.5 75.0%，GR00T N1.7 55.0% |

这是论文报告的实测结果，但只在上述固定相机、任务族和 20 trials/task 设置下成立；不能外推到移动机器人、双臂、人形或任意相机布局。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么**：

- 在单条示教条件下不更新参数，生成动作 chunk；论文在 RoboCasa-ICL 与真实 Franka 设置中均报告成功案例。
- 通过训练期监督，让当前观测对示教 chunk 的注意力随任务阶段移动；图 3 给出 onion placement 的注意力可视化，ST-ICL 的注意力加权均值索引随执行推进。
- 通过光流监督，让示教帧视觉 attention 更集中在机械臂、夹爪、被操作物体等运动区域；图 4 给出与 ContextFlow 的对比。
- 消融显示 Temporal Alignment 对 Group A 更关键（去掉后 Group A 从 27.1 降到 21.2），Motion-Guided Perception 对 Group B 更关键（去掉后 Group B 从 30.7 降到 22.9）——这是论文的组内分解，不能泛化成“时间只对组合任务、空间只对新物体”的普遍定律。

**不能做什么/未验证什么**：

- 论文没有报告失败案例分类、恢复行为、碰撞或长时程误差；表 II 中如 “Place marshmallow in sink” 与 “Place marshmallow in mug” 对 ST-ICL 也为 0.0，说明并非所有任务都能完成。
- 仿真任务局限在 RoboCasa-ICL 的厨房操作与对象/目标重组合；真实机器人只有 shelf/drawer 与 4 个未见物体，20 trials/task。
- 论文未报告推理延迟、控制频率、显存、上下文长度上限；不能仅凭“推理不使用 alignment/flow”断言部署实时性。
- 论文未验证示教质量差、示教与执行相机变化、示教来自人类视频、跨机器人本体时的表现；ST-ICL 的演示格式包含 multiview images、proprioceptive states 与 actions，不是任意视频提示。

### 6.1 隐含假设 (Hidden Assumptions)

1. **阶段可由视觉与 gripper mode 对齐**：Temporal Alignment 假设 DINOv3 视觉距离加 gripper mismatch 能定义合理阶段；视觉外观相同但阶段不同、或 gripper 信号噪声大时可能失效。
2. **运动区域就是任务相关区域**：Motion-Guided Perception 假设光流高幅值区域值得保留；如果任务关键信息在静态背景（例如目标位置的静态标记），或夹爪运动主导而物体不动，监督目标可能偏。
3. **同任务配对示教可训练**：训练时每条轨迹有同任务另一 episode 的示教；测试时也假设能提供目标任务单条示教。
4. **Soft-DTW 单调路径合理**：假设执行与示教 chunk 的对应具有时间单调性；执行中出现回退、重试或非单调行为时，对齐路径可能不合适。
5. **冻结 DINOv3/RAFT 可迁移**：对齐与光流目标依赖冻结模型；论文未报告跨相机域或低纹理场景的敏感性。
6. **阈值与 floor 可移植**：0.5 pixels 光流阈值、ρ=0.5 的 mass floor、跳过“几乎无/全运动”帧的规则，是本文实现选择；论文未证明这些超参对所有任务族普遍最优。

## 7. 与相关工作对比 (Comparison)

| 方法 | 类型 | 适配方式 | Seen avg | Unseen overall | 备注 |
|---|---|---:|---:|---:|---|
| ST-ICL | 时空 ICL | 单示教，无任务特定训练 | 52.1 | 28.9 | 本文；训练期两个辅助目标，推理不需要 alignment/flow |
| ContextFlow | ICL | 压缩 context tokens；测试时 1 条示教 | 42.1 | 15.2 | 论文中最强 ICL 基线；图 3 称其 compressed slots 无时间顺序 |
| BPP | ICL | prompt/context；测试时 1 条示教 | 32.7 | 3.2 | 图 3 称其注意力偏向单一 temporal token |
| ICRT | ICL | 测试时 1 条示教 | 0.0 | 0.0 | 表 I/II 未完成任务；正文未展开架构细节 |
| π0.5 | VLA | 在 seen tasks 训练；未见 zero-shot | 38.2 | 16.5 | fine-tuned unseen 为 12.2 |
| OpenVLA-OFT | VLA | 在 seen tasks 训练；未见 zero-shot | 16.3 | 1.8 | fine-tuned unseen 为 6.7 |
| GR00T N1.7 | VLA | 在 seen tasks 训练；未见 zero-shot | 24.1 | 6.2 | fine-tuned unseen 为 21.6，是 ST-ICL 的最强总体基线 |

> 表内数字来自表 I/II；VLA 的 unseen zero-shot 与 fine-tuned 是不同适配条件。ST-ICL 的 28.9 是无任务特定训练、单示教条件下的总体未见平均；fine-tuned GR00T N1.7 的 21.6 使用每未见任务 50 条示教继续训练 10,000 steps。论文没有把两者说成相同数据预算。

**面试 Tip**：如果被问“为什么不把示教直接拼进 prompt”，答：ST-ICL 的关键不是把上下文变长，而是用 Soft-DTW 监督“阶段对齐”、用 RAFT 光流监督“运动区域”，并且这两个监督只在训练期存在；推理接口仍然只是单示教条件化的动作生成。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做单示教模仿/in-context imitation 的研究者；做 demo-conditioned VLA、需要设计上下文注意力的工程师；想在真实 Franka 上评估单示教适配的机器人学习工程师。
- **建议章节路径**：先读 §III-A 问题设定 → §III-C Temporal Alignment → §III-D Motion-Guided Perception → §IV-B 训练/评测条件 → §IV-D 消融 → §IV-E 真实机器人；§II Related Work 可快速扫读。
- **可跳过的部分**：如果你已熟悉 VLA 与 one-shot imitation 的基本分类，§II-A/II-B 可跳；参考文献表不必逐条读。若你只关心预训练 scaling 或基础模型数据配方，这篇不提供相应信息，读摘要与 §5.1 即可。
- **不值得精读的理由**：如果你不做机器人学习、不需要单示教适配、或只关心移动/双臂/人形操作，这篇的验证域较窄，精读收益有限。

---

[← Back to Theory](./README.md)

**关键引用**：[论文](https://arxiv.org/abs/2612.28200)