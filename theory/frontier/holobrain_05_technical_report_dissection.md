# HoloBrain-0.5：标准化 URDF 与双动作头的跨本体 VLA (HoloBrain-0.5 Technical Report)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-11-29
>
> **论文**: HoloBrain-0.5 Technical Report
> **链接**: https://arxiv.org/abs/2611.34449
> **核心定位**: 它把跨本体问题前移到 URDF：先把关节轴、坐标系、TCP 标准化，再用关节图动作空间接连续 diffusion 与离散 residual FSQ 两个动作头；离散预训练收敛快、开箱强，连续后训练强。
>
> **证据口径**: 本文以 arXiv:2611.34449v1（2026-11-25）的 HTML/PDF 正文为证据。来源记录中的候选摘要为截断片段（止于 “generates action chunks by”），未用于补写正文未给出的主张；就可见文本与正文摘要一致，未发现需以元数据摘要替代正文的实质冲突。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 标准化 URDF 与关节图动作空间可让 15 类本体共享接口；离散变体预训练更强，连续变体后训练更强。 |
| 适合精读 | 做跨本体动作空间、URDF canonicalization、离散动作 tokenization 的读者，重点看 §3.1、§3.3、§4.1、§4.4。 |
| 可以跳过 | 只关心高层 VLA 综述或纯语言模型，距离中等。 |
| 落地可行性 | 中：需要可靠 URDF、TCP 约定与相机标定，工程前置成本不低。 |
| 主要风险 | 离散模型少样本后训练退化；当前无记忆机制；动作块时长随 FPS 变，不能当历史窗口。 |

💡 **X-Ray 开场**

这篇论文解决的是“不同机器人关节数、坐标系、相机配置不一样，VLA 怎么共享一个动作空间”的问题。它发现：先把 URDF 的关节轴、坐标系和 TCP 统一，再用同一个关节图表示状态与动作，连续 diffusion 和离散 residual FSQ 两种动作头都能工作；离散头在预训练阶段收敛更快、开箱更强，连续头在后训练后更强。对 VLA 研究者意味着：跨本体不只是“混数据”，还要先把动作空间的几何语义对齐。

📍 **研究全景时间线**

```
2022 RT-1 → 2023 RT-2 / Open X-Embodiment → 2024 OpenVLA / π0
→ 2025 π0.5 / GR00T N1 → 2026 HoloBrain-0 → 2026 HoloBrain-0.5（本文）
```

本文位置：在 HoloBrain-0 的 joint-centric 架构上，补 URDF 标准化、离散动作头和 10,000 小时级预训练。局限：当前无记忆机制；离散后训练退化；标定与 URDF 依赖强。

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 模型/变体 | 动作生成 | 本体表示 | 论文明确归属的架构点 | 数据/评测角色 |
|---|---|---|---|---|
| HoloBrain-0 | diffusion（由 §3.2 称连续变体沿用其 diffusion objective 推得） | joint-centric + 显式 FK 特征 | Qwen2.5-VL-3B；decoder 6 层、256 维 | 约 3,500 小时、7 类本体；7 任务后训练 85.32% |
| HoloBrain-0.5-Continuous | diffusion action chunk | 标准化 URDF 的 canonical joint graph | Qwen3.5-2B；decoder 10 层、384 维；并行图像/文本/时序-关节三分支 + 查询依赖路由（仅此变体明确） | 10,006.5 小时、15 类；7 任务后训练 94.52% |
| HoloBrain-0.5-Discrete | residual FSQ tokenizer + delayed autoregression | 论文称与连续变体相同的 canonical joint-centric representation 与 multimodal conditioning interface | 虚拟关节瓶颈；Q=3、K=1000；码/提示延迟自回归 | 7 任务开箱 87.76%；同设置后训练降至 69.74% |
| HoloBrain-0.5-Continuous (D-Init.) | 用离散模型共享参数初始化，离散动作头换成 diffusion 头 | 同连续变体 | 不是独立预训练数据配方 | 11 任务 79.07%；Piper→Piper-X 零样本 63.28%；Franka/移动双臂/G1 适配 |
| π0 | diffusion/flow（论文 §2.1 归类） | 论文未给统一本体表示描述 | 基线 | 7 任务 68.08%；11 任务 62.60%；零样本 27.64% |
| π0.5 | 论文未说明其动作头 | 论文未给统一本体表示描述 | 论文只述异构 co-training 与 contextual conditioning | 7 任务 86.25%；11 任务 69.41%；零样本 17.44%；Franka 85.0% |

> 注意：HoloBrain-0.5-Continuous 与 HoloBrain-0.5-Discrete 共享标准化 URDF/关节图动作表示；虚拟关节瓶颈只明确属于离散 tokenizer。论文 §3.2 只把并行三分支注意力与查询路由归给连续变体的动作解码器；离散动作专家是否采用同一注意力结构，正文未说明，不能写成“共享”。

### 1.2 关键机制

1. **URDF 标准化先于策略学习**。旋转关节统一到局部 z 轴，移动关节沿正 z 轴，TCP 朝外 +z；用 proper rotation 把原始运动轴转到 z 轴，同时补偿 attached transform，保证物理几何与轨迹不变。
2. **canonical joint graph 同时表示状态与动作**。策略保留选定关节的子 link，用其 6-DoF pose 构造动作空间，并把关节间 hop distance 嵌入表示。双臂末端在 HoloBrain-0.5 中被一条 unit-hop 边连接，缩短跨臂距离。
3. **连续变体改注意力组织方式**。HoloBrain-0 顺序做图像、文本、时序-关节注意力；0.5 改成三条独立参数化分支并行，再用 query-dependent router 加权求和，避免“最后处理的模态”偏置。
4. **离散变体用虚拟关节压缩轨迹**。每条 motion chain 放 V_c 个虚拟关节，聚合真实节点特征；再用 residual FSQ 生成码网格，最后用 delayed autoregression 分组预测码。
5. **数据侧补 3D 几何元数据**。机器人轨迹带机器人-相机变换和标准化 URDF；人手数据用 3D 手关节构造 gripper abstraction；缺失标定用人工对应点 + bundle adjustment 恢复。

⚡ **Eureka Moment**：THE 关键洞见是——跨本体的共享接口不能只靠“更多数据”，而要先把每个本体的关节轴、坐标系、TCP 和运动学图变成同一几何语义；在这个接口上，连续 diffusion 与离散 token 只是两种可替换的动作头。

### 1.3 信息流/架构图

```text
语言 τ + 当前相机 I_h + 数值状态 s_h + 标准化 URDF U + 标定 C
                         │
                         ├─ 连续：动作查询
                         │    ├─ 图像 3D 位置编码注意力
                         │    ├─ 文本 1D RoPE 注意力
                         │    └─ 时序-关节相对位置注意力
                         │    → query-dependent router 加权
                         │    → diffusion head → A(h:h+H)
                         │
                         └─ 离散：冻结的 tokenizer
                              ├─ 真实节点 + 虚拟节点图注意力
                              ├─ residual FSQ → 码网格 Z(V×T×Q)
                              ├─ 码/提示 delayed autoregression
                              └─ 状态条件解码器 → A(h:h+H)
```

关键边界：输入是当前控制步的同步相机观测，不是历史帧序列；输出是未来动作 chunk。动作 chunk 不是记忆窗口。

## 2. 数学核心

📌 **Napkin Formula**：

```text
先把 URDF 关节轴/TCP 标准化成同一几何语义，再在关节图上预测未来动作 chunk：
A(h:h+H) ~ πθ(· | I_h, τ, s_h, U, C)
```

### 2.1 策略接口

目标：在控制步 h，给定语言指令 τ、同步相机观测 I_h、数值机器人状态 s_h、标准化 URDF U、相机标定 C，预测未来动作 chunk。

```text
A(h:h+H) ~ πθ(· | I_h, τ, s_h, U, C)
```

| 符号 | 含义 |
|---|---|
| h | 当前控制步 |
| H | 未来动作 chunk 的帧数 |
| I_h | 当前控制步的同步相机观测集合 |
| τ | 语言指令 |
| s_h | 当前数值机器人状态 |
| U | 标准化后的 URDF |
| C | 相机内参与机器人-base 外参 |
| A(h:h+H) | 未来动作 chunk |

直觉：传统 VLA 只给图像和语言；HoloBrain 显式把“机器人长什么样、相机装在哪”作为条件，让动作值与其物理效果对齐。注意：这里没有历史帧输入；I_h 是当前时刻观测。

### 2.2 URDF 标准化

对关节 j，原始单位运动轴为 a_j，选择 proper rotation Stilde_j 满足：

```text
Stilde_j · zhat = a_j,   zhat = [0, 0, 1]
```

然后把关节 origin 后旋转，并把轴替换为 zhat：

```text
M(a_j, q_j) = Stilde_j · M(zhat, q_j) · Stilde_j^{-1}
Tprime_o,j = T_o,j · Stilde_j
Tprime_CjX = Stilde_j^{-1} · T_CjX
Tprime_PjX(q_j) = T_PjX(q_j)
```

| 符号 | 含义 |
|---|---|
| M(u, q) | 绕/沿轴 u 的旋转或移动 |
| T_o,j | 关节 origin |
| C_j | 关节的直接子 link |
| X | 子 link 下的视觉/碰撞/惯性/下游关节帧 |
| P_j | 父 link |

直觉：子 link 的模型朝向被改成 canonical 方向，但 attached geometry、惯性帧和下游运动学保持原位；所以录制的关节轨迹仍然有效。论文对 15 个本体在零位和两个确定性非零位检查共享 link 位置与视觉几何 pose。TCP 统一为朝外 +z，并为每个本体指定一次 wrist-roll rot_z。

### 2.3 虚拟关节与离散码

对一条有 n_c 个 link/finger 条目的 motion chain c：

```text
V_c = floor(n_c / ρ) + 1
V = Σ_c V_c
Z ∈ {0, ..., K-1}^{V×T×Q}
```

| 符号 | 含义 |
|---|---|
| n_c | 单条 motion chain 的 link/finger 条目数 |
| ρ | 虚拟关节分配比例，默认 6 |
| V_c | 该链的虚拟关节数 |
| V | 所有链的虚拟关节总数 |
| T | 时间 patch 数 |
| Q | residual stage 数 |
| K | 每个 stage 的索引数 |

默认 FSQ 标量 levels 为 (8,5,5,5)，用 mixed-radix basis (1,8,40,200) 打包成 K=1000；Q=3。V 取决于单链 n_c，不是整张 joint graph 的总节点数。论文给出的 V=4、T=16、Q=3 是一个示例配置，不是所有本体的固定值。

### 2.4 延迟自回归

每个码格 i=(v,t,q) 的延迟为：

```text
δ_i = t + v + q
G_ℓ = { i : δ_i = ℓ }
B(i,j) = 1[t' ≤ t] · 1[q' ≤ q]
pθ(Z | c) = ∏_ℓ ∏_{i∈G_ℓ} pθ(Z_i | Z_{P(i)}, c)
轮数 = T + V + Q - 2
```

| 符号 | 含义 |
|---|---|
| v | 虚拟关节索引 |
| t | 时间 patch 索引 |
| q | residual stage 索引 |
| G_ℓ | 第 ℓ 个延迟步一起预测的码格 |
| P(i) | 允许作为条件的更早码位置 |
| B(i,j) | 只允许看更早时间、更粗 residual stage 的掩码 |

直觉：串行生成所有码需要 V·T·Q 次策略评估；延迟方案把同一对角线上的码并行预测，轮数降为 T+V+Q-2。论文的 V=4、T=16、Q=3 示例给出 21 轮；但 V 随本体运动链条目数变化，21 轮不是所有本体的通用推理轮数。

> **时序口径**：均匀间隔下，K 个采样帧的首末跨度是 (K-1)×Δt；若从当前参考 t 预测 t+1 至 t+H，终点距当前参考是 H×Δt。表 8 的默认 tokenizer 设置给 H=64 帧、current-state length=1 帧；若动作帧率 30 FPS，则终点距当前约 64/30≈2.13 s，首末动作帧跨度约 63/30=2.10 s；若 10 FPS，则约 6.4 s 与 6.3 s。论文数据 FPS 从 10 到 30 不等，不能把 30 FPS 当作所有实验统一值。

## 3. 带数字走一遍：玩具例子

> 以下为假设的算术例子，只验证 token 数与延迟轮数，不代表论文模型性能。

假设一个单链本体，n_c=6，ρ=6，则：

```text
V_c = floor(6/6) + 1 = 2
```

取 T=4 个时间 patch，Q=2 个 residual stage，H=8 帧。则码格总数：

```text
V×T×Q = 2×4×2 = 16 个码
```

延迟轮数：

```text
T + V + Q - 2 = 4 + 2 + 2 - 2 = 6 轮
```

按 δ=t+v+q 分组，t∈{0,1,2,3}，v∈{0,1}，q∈{0,1}：

| 延迟 δ | 码格数 | 例子 |
|---|---|---|
| 0 | 1 | (0,0,0) |
| 1 | 3 | (1,0,0), (0,1,0), (0,0,1) |
| 2 | 4 | (2,0,0), (1,1,0), (1,0,1), (0,1,1) |
| 3 | 4 | (3,0,0), (2,1,0), (2,0,1), (1,1,1) |
| 4 | 3 | (3,1,0), (3,0,1), (2,1,1) |
| 5 | 1 | (3,1,1) |

合计 1+3+4+4+3+1=16，轮数 6，与公式一致。若某个码是 (v=1,t=2,q=1)，δ=4；它只能读 δ<4 且 t'≤2、q'≤1 的码，不能读 t'=3 的码。这个例子说明：延迟方案不是“一次生成全部”，而是用因果掩码把可并行的码分组。

## 4. 工程视角

**推理轮数与延迟**。离散解码的串行轮数是 T+V+Q-2；V 随本体变化，所以 21 轮只属于论文的 V=4、T=16、Q=3 示例。论文未给实际 wall-clock 延迟、每轮 batch 大小、硬件或显存；不能把轮数直接换算成固定毫秒数。

**动作块时长**。H=64 是表 8 默认 tokenizer 的未来动作块长度，不是视觉历史窗口。动作块物理时长随 FPS 变化；在 30 FPS 下约 2.13 s 到终点，在 10 FPS 下约 6.4 s。工程部署必须把“动作帧率”与“控制频率”分开核对。

**记忆机制**。论文明确说 HoloBrain-0.5 当前只从当前时间步的视觉观测做决策，未来版本才加入 memory mechanisms 与 temporal pretraining。因此：动作 chunk 是未来预测区间，不能当作历史上下文或记忆窗口；task-level key frame reference images 是预训练时对部分任务随机提供的任务条件，不是在线历史记忆。

**部署前置成本**。URDF 标准化要求每个本体有可靠 URDF、TCP 朝外 +z 约定和 wrist-roll rot_z；相机标定缺失时要用人工对应点 + bundle adjustment 恢复，并做多视角重投影人工检查。这不是“拿到数据就能训”的零成本流程。

**量化误差**。离散 tokenizer 用 3 个 residual FSQ stage、K=1000，训练时对每个 residual prefix 都算重建损失并加 FK 监督；但论文没有给重建误差的数值表。工程上应把 K、Q、V 当作可调参，而不是已证明最优。

## 5. 数据与评测

### 5.1 预训练数据

| 数据类型 | 时长（小时） | 说明 |
|---|---:|---|
| 真实机器人 | 5,704.3 | Horizon、ABC-130K、AgiBot、DROID、RH20T、Table30 等 |
| 仿真 | 3,470.3 | Genie Sim 3.0、BEHAVIOR-1K、RoboCasa、RoboTwin、InternData-A1 等 |
| 人手操作 | 831.9 | EgoDex；用 3D 手关节构造 gripper abstraction |
| 合计 | 10,006.5 | 15 个 embodiment categories；Table 1 四舍五入为 10,007 |

HoloBrain-0 约 3,500 小时、7 类本体；0.5 扩到 10,006.5 小时、15 类。论文对开源数据缺失标定的情况，用人工对应点初始化 + 多视角三角化 + bundle adjustment 联合优化相机内参、外参和 landmark 位置。

### 5.2 仿真闭环评测

六个 setting、三个 simulator：RoboTwin 的 clean、randomized、UR5-WSG 三个 50-task 设置，以及 LIBERO、LIBERO-Plus、RoboCasa。每个 model checkpoint 共评 21,430 episodes；指标是六个 per-setting success rate 的未加权平均。

| 模型 | 结果 | 条件 |
|---|---:|---|
| HoloBrain-0.5-Continuous | 49.71% | 预训练后 |
| HoloBrain-0.5-Discrete | 56.77% | 预训练后；50,000 steps 时 47.34% |
| HoloBrain-0.5-Continuous (D-Init.) | 高于 continuous baseline | 论文只给绘制 checkpoint 的曲线判断，未给最终单一均值 |

### 5.3 真实机器人设置

前两个真实机器人 benchmark 共 18 个任务：7 任务单本体 + 11 任务双臂；另有 11 个形态适配任务分布在三个本体上。

| 设置 | 模型 | 结果 | 条件 |
|---|---|---:|---|
| 7 任务开箱 | H-0.5-Discrete | 87.76% | 无 task-specific post-training；不是 zero-shot 任务 |
| 7 任务开箱 | H-0.5-Continuous | 79.65% | 同上 |
| 7 任务开箱 | H-0.5-Continuous (D-Init.) | 83.62% | 同上 |
| 7 任务少样本后训练 | H-0.5-Continuous | 94.52% | 每任务 200 条 demonstration，单本体 |
| 7 任务少样本后训练 | H-0.5-Continuous (D-Init.) | 90.53% | 同上 |
| 7 任务少样本后训练 | π0.5 | 86.25% | 同一设置 |
| 7 任务少样本后训练 | HoloBrain-0 | 85.32% | 同一设置 |
| 7 任务少样本后训练 | π0 | 68.08% | 同一设置 |
| 7 任务少样本后训练 | H-0.5-Discrete | 69.74% | 从开箱 87.76% 下降 |
| 11 任务大规模后训练 | H-0.5-Continuous (D-Init.) | 79.07% | 约 300 小时、38 任务中选 11 个；每任务 2–40 小时 |
| 11 任务大规模后训练 | π0.5 | 69.41% | 同一设置 |
| 11 任务大规模后训练 | π0 | 62.60% | 同一设置 |
| Piper→Piper-X 零样本 | H-0.5-Continuous (D-Init.) | 63.28% | 5 任务；Piper-X 在其他任务见过，但评估的 task–Piper-X 组合未见过 |
| Piper→Piper-X 零样本 | π0 | 27.64% | 同上 |
| Piper→Piper-X 零样本 | π0.5 | 17.44% | 同上 |
| Franka 单臂适配 | H-0.5-Continuous (D-Init.) | 89.2% | 同一 DROID 子集后训练；5 任务 |
| Franka 单臂适配 | π0.5 | 85.0% | 同上；π0.5 在 cup placement 上 95.8% 略高于 95.0% |
| 移动双臂适配 | H-0.5-Continuous (D-Init.) | 92.94% | 同一目标本体 demonstration；3 任务 |
| 移动双臂适配 | π0.5 | 73.83% | 同上 |
| Unitree G1 人形适配 | H-0.5-Continuous (D-Init.) | 70.24% | 预训练无 G1 数据；3 任务；HoloMotion-1 做全身运动跟踪 |
| Unitree G1 人形适配 | π0.5 | 11.00% | 同一目标本体 demonstration；3 任务；源文未说明 π0.5 的预训练数据是否含 G1 |

> 解读边界：真实机器人指标是 milestone-weighted progress score，不是统一二值成功率；“Close laptop”是二值成功。跨论文比较时要注意评分协议不同。论文提供的正文未给多种子方差或置信区间，仿真均值是六个 setting 的未加权平均。

## 6. 能力与失败模式

### 6.1 能做什么

- **跨本体动作接口**：用标准化 URDF 与 joint graph 表示不同关节数、不同运动学结构的机器人；15 类本体参与预训练。
- **离散动作开箱强**：7 任务无任务特定后训练时，H-0.5-Discrete 平均 87.76%，高于连续 79.65% 与 D-Init. 83.62%。
- **连续动作后训练强**：7 任务少样本后训练，H-0.5-Continuous 94.52%，高于 π0.5 的 86.25%；11 任务大规模后训练，D-Init. 79.07%，高于 π0.5 的 69.41%。
- **已见本体上的任务迁移**：Piper→Piper-X 五任务零样本，D-Init. 63.28%；但这不是“未见本体”的零样本，Piper-X 在其他任务上出现过。
- **形态适配**：Franka、移动双臂、G1 人形在目标本体 demonstration 后均有提升；G1 预训练无数据仍达 70.24%，但任务数只有 3 个。

### 6.2 不能做什么/主要风险

- **离散模型不适合少样本后训练**：7 任务从 87.76% 降到 69.74%，论文明确说当前离散模型不很适合 few-shot post-training，未来再查。
- **没有记忆**：当前只从当前时间步视觉观测决策；长程历史、在线记忆不在本版能力内。
- **动作块不是记忆窗口**：H=64 是未来动作预测长度；不能把它写成历史上下文窗口，也不能把单一设置的步长写成所有实验共有的记忆窗口。
- **URDF/标定依赖**：标准化需要可靠 URDF、TCP 方向和 rot_z；缺失标定要人工恢复。换新平台时这些是前置工作。
- **模型归属不能混**：并行三分支 + 查询路由只在连续变体 §3.2 明确；虚拟关节只在离散 tokenizer 明确；D-Init. 是连续模型，11 任务 79.07% 属于 D-Init.，不是普通连续变体。
- **作者主张 vs 实测**：作者主张显式运动学规范化与互补动作空间表述支持跨本体学习；正文没有做“去掉 URDF 标准化”的消融，不能把这写成唯一主因。

### 6.3 隐含假设

1. 每个本体的 URDF 准确，且 TCP +z、wrist-roll rot_z 可被人工稳定定义。
2. 相机标定可靠，或可通过人工对应点 + bundle adjustment 恢复到可用精度。
3. task-level key frames 只对部分任务提供，模型仍能从语言和当前图像推断其余任务条件。
4. 仿真六 setting 的未加权平均能代表预训练趋势；正文未给方差。
5. progress score 的 milestone 权重在不同任务间可比较；跨论文比较时这一点并不自动成立。
6. V=4、T=16、Q=3 的 21 轮只是示例；实际部署要按本体重新算 V 与轮数。

## 7. 与相关工作对比

| 对比点 | HoloBrain-0 | H-0.5-Continuous | H-0.5-Discrete | π0 | π0.5 |
|---|---|---|---|---|---|
| 动作头 | diffusion（由 §3.2 推得） | diffusion | residual FSQ + delayed AR | diffusion/flow（§2.1 归类） | 论文未说明 |
| 本体表示 | joint-centric + FK | 标准化 URDF 关节图 | 同一 canonical joint-centric representation；虚拟关节瓶颈 | 论文未给统一描述 | 论文未给统一描述 |
| 预训练数据 | 约 3,500 h、7 类 | 10,006.5 h、15 类 | 同左 | 论文未在本文给统一小时数 | 论文未在本文给统一小时数 |
| 7 任务后训练 | 85.32% | 94.52% | 69.74% | 68.08% | 86.25% |
| 11 任务后训练 | 未报告 | 未报告 | 未报告 | 62.60% | 69.41% |
| 跨本体证据 | 较少 | 连续后训练强 | 开箱强、后训练退化 | 基线 | 基线；异构 co-training/contextual conditioning |

**面试 Tip**：被问 HoloBrain-0.5，不要只说“跨本体混数据”。要答：它先做 URDF 轴/TCP 标准化与关节图动作空间；连续 diffusion 与离散 residual FSQ + 延迟 AR 是两个动作头；离散预训练收敛快、开箱强，连续后训练强；D-Init. 是桥接；当前没有记忆，H=64 是未来动作块不是历史窗口。

## 8. 精读建议

- **值得精读原文的人**：
  1. 做跨本体动作空间、URDF canonicalization 的研究者；
  2. 要把 VLA 迁到新机器人平台、需要评估 URDF/标定成本的工程师；
  3. 做离散动作 tokenization、residual FSQ、delayed autoregression 的研究者。
- **建议章节路径**：先读 §3.1（URDF 标准化）→ §3.3（离散 tokenizer 与延迟 AR）→ §4.1（预训练闭环）→ §4.4（形态适配）→ Appendix A.4（默认 tokenizer 设置）。Related Work 可在熟悉 VLA 谱系后跳过。
- **不值得精读的理由**：如果不做机器人学习、只关心通用 VLM，或已经非常熟悉 diffusion policy / FSQ / 跨本体数据混合，读摘要与 §3.1 即可。

---

[← Back to Theory](./README.md)

关键引用：[HoloBrain-0.5 Technical Report, arXiv:2611.34449](https://arxiv.org/abs/2611.34449)