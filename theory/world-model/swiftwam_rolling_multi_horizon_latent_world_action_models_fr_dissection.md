# SwiftWAM：从零训练的滚动多时域 latent 世界动作模型 (SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-18
>
> **论文**: SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation
> **链接**: https://arxiv.org/abs/2612.29342
> **核心定位**: 用冻结的小型视觉特征与从零训练的轻量 latent WM + Flow-IDM，替代十亿级视频/VLM 主干，在单张 RTX 4090 上做 15–30 Hz 闭环操作。
>
> **版本说明**: 依据 arXiv:2612.29342v1 的 HTML 全文（来源标注 17 Dec 2026）。候选摘要为截断片段，未发现需以官方 PDF 覆盖元数据摘要的差异记录；本文数字以正文表格为准。

## ⚡ 快速判断

| 维度 | 判断 |
|------|------|
| 核心结论 | 在冻结 DINOv2-S/v3-S 与 Flan-T5-Large 特征之上，从零训练 1-NFE 滚动多时域 latent WM 与 language-blind Flow-IDM，可在多个仿真基准达到强结果，并在 RTX 4090 上实时部署 |
| 适合精读 | 做高效 WAM/VLA 部署、多时域预测、低延迟闭环控制、记忆增强操作的研究者与工程师 |
| 可以跳过 | 只关心十亿级视频预训练、开放世界跨本体泛化、或大规模真实机器人泛化的人 |
| 落地可行性 | 中高：单卡 4090 有明确延迟与真实机器人结果，但真实任务仅 3 类、69 次受控试验，且依赖仿真数据与冻结特征 |
| 主要风险 | 主表 full-scale 模型为单 seed；强项集中在语言复述与隐藏线索记忆，PRO-Pos/LGX 等重布局任务仍弱；异步与 FP8 的精度代价未系统拆解 |

💡 **X-Ray 开场**
这篇论文问：如果不用十亿级视频/VLM 主干，WAM 最小能多小仍能高频控制？作者发现，未来信息并不集中在最近几帧，稀疏远时域 slots 能补足任务条件信息；于是用 1-NFE 滚动去噪和 language-blind IDM 把“视觉规划”和“动作执行”拆开。对 VLA 研究者，这意味着“预测未来 latent”未必需要大主干，关键是预测什么时域、如何滚动，以及把语言从动作解码器中拿走。

📍 **研究全景时间线**（仅列来源参考文献明确年份的少量节点）

```text
[2023] LIBERO 基准 / ACT 动作分块 / DINOv2
   → [2025] RoboTwin 2.0 / DINOv3 / OpenVLA-OFT / π0.5
   → [2026] SwiftWAM（本文）
             ↓
   当前位置：compact from-scratch latent WAM + 滚动多时域 + 异步实时执行
   局限：真实任务规模小，重布局与跨本体仍待验证
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

先明确窗口语义，避免把预测区间误当记忆窗口：

| 窗口类型 | 论文中的具体设置 | 用途 | 关键提醒 |
|---|---|---|---|
| 已观测历史 | 标准 SwiftWAM：主视角最近 H=4 帧 `{z_{t-3},...,z_t}`；IDM 读 `z_{t-3:t}` | 世界模型条件上下文 / IDM 动作条件 | 这是历史帧，不是未来预测 |
| 未来预测 | 近端 `{t+1,...,t+8}`；远端 RoboTwin `{t+16,24,32,48,64}`，LIBERO `{t+16,24,32}` | WM 预测未来视觉 latent | 终点距当前 t 是偏移量×Δt，不是历史长度 |
| 动作 chunk | K=16 个低层控制步，覆盖 8 个近端视觉帧 | IDM 输出动作 | 控制步长度，不是记忆窗口 |
| 长历史记忆 | SwiftWAM-Hist：最多 64 个过去帧，4×4 空间池化后每帧 16 tokens，最多 1024 tokens | MIKASA 长程记忆 | 仍为已观测历史，不是未来 slots |

> 均匀间隔下，K 个已观测历史帧的首末跨度是 `(K−1)×Δt`；若从当前 t 预测 `t+1` 到 `t+H`，终点距当前参考是 `H×Δt`。例如 H=4 历史 `{t-3,...,t}` 首末跨度是 3Δt；近端未来 `{t+1,...,t+8}` 终点距 t 是 8Δt。

**逐模型归属：**

| 模型/变体 | 架构与训练 | 数据开放/训练协议 | 记忆与上下文 | 未来 slots | 典型用途 |
|---|---|---|---|---|---|
| SwiftWAM | 冻结 DINOv2-S 或 DINOv3-S + 冻结 Flan-T5-Large；WM 与 Flow-IDM 从随机初始化训练 | RoboTwin Clean-50/2D/3D；LIBERO Std/2D/Synth；MIKASA 用于 Hist 变体 | 标准 H=4 最近主视角；IDM 读 `z_{t-3:t}` | 近端 1–8 + 稀疏远端；LIBERO M=11，RoboTwin M=13 | 同步仿真/离线评估 |
| SwiftWAM-Async | 与 SwiftWAM 同源模块，执行流水线异步化 | 同上；RoboTwin 将 feature canonicalization 折入 WM 的 `t+0` slot | 仍用最近历史；IDM 使用上一周期缓存近端计划，偏移一帧 | 同 SwiftWAM | 低延迟真实部署 |
| SwiftWAM-Hist | 同一滚动 backbone，仅替换上下文编码 | MIKASA-Robo-VLA；DINOv3-S 主结果 66.4%，DINOv2-S 对照 54.8% | 用池化全 episode 历史替代短窗口；无额外 memory head | 保留 far slots | 部分可观测长程记忆 |

**模块职责：**

| 模块 | 输入 | 输出 | 训练/推理差异 |
|---|---|---|---|
| 冻结视觉编码器 | 主视角/腕部图像 | 16×16×384 特征网格 | 冻结；DINOv2-S 或 DINOv3-S 约 22M |
| 冻结语言编码器 | 指令文本 | 文本 embedding | 冻结 Flan-T5-Large，341M；WM 用 cross-attention |
| 滚动 WM | 最近主视角历史、当前腕部特征、未来 slots、语言 | 未来视觉 latent 计划 | 训练多时域 flow matching；推理每步 1-NFE，episode 起点 4-step Euler 初始化 |
| Flow-IDM | 最近主视角、近端视觉计划、当前腕部、proprioception | K 步动作 chunk | language-blind；不读远端 slots；独立训练 |
| Async 执行器 | 缓存近端计划、最新腕部与本体状态 | 立即动作；后台更新 WM | 将 WM 移出关键路径 |

### 1.2 关键机制

- **滚动多时域而非一次性长视频生成**：每个决策步只做 1-NFE；近端 slots 从部分去噪的缓存继续细化，远端 slots 从接近噪声重新刷新，避免陈旧长程缓存拖累。
- **稀疏远时域 slots 是关键设计**：信息探针显示任务条件信息在近端较弱、远端更高；容量 sweep 中 far slots 能以更小模型换取更高成功率。
- **语言只进入 WM，不进入动作解码器**：Flow-IDM 是 language-blind，只读近端视觉计划、最近主视角、腕部与本体状态；作者把这种 plan bottleneck 视为语言复述鲁棒性的来源之一。
- **异步解耦**：SwiftWAM-Async 用上一周期缓存近端计划先解码动作，当前步 WM 更新在动作发出后异步执行；这是把 WM 延迟从控制关键路径移开。
- **记忆不是新增 head**：SwiftWAM-Hist 只改上下文为全 episode 池化历史，仍复用同一滚动 backbone；注意这不是把 far slots 当记忆，far slots 仍是未来预测。

⚡ **Eureka Moment**：未来视觉计划不必靠大主干“全生成”，只需用稀疏远时域监督任务条件、用 1-NFE 滚动缓存维持近端连贯，再让一个不看语言的 IDM 把近端计划落到动作。

### 1.3 信息流/架构图

```text
主视角/腕部图像 ──冻结 E_vis──→ z_t, w_t（16×16×384）
指令文本 ───────冻结 T5──────→ e_l
                                  │
最近历史 z_{t-3:t} ───────────────┐
当前腕部 w_t ─────────────────────┤
未来 slots {t+1..t+8, far} ────────┴→ 滚动 WM（1-NFE）
                                        │
                                        ├─→ 近端视觉计划 ẑ_{t+1:t+8}
                                        │
z_{t-3:t} + 近端计划 + w_t + q_t ─→ language-blind Flow-IDM → 动作 chunk
                                        │
                                        └─→ 执行；Async 时先读上一周期缓存计划，
                                            当前 WM 更新在动作发出后异步进行
```

## 2. 数学核心

📌 **Napkin Formula**

```text
核心：未来 latent 用滚动 1-NFE flow matching 预测；动作由只看近端计划的 language-blind Flow-IDM 解码。
```

目标：训练一个多时域 latent 世界模型，使近端未来连贯、远端未来携带任务条件信息；再训练一个独立 IDM 从近端计划恢复动作。

**滚动噪声偏移：**

```text
σ_α(u) = u / (α − (α−1)u),  u ∈ [0,1],  α=13
```

**WM 多时域 velocity loss：**

```text
L_WM(θ) = E[ (1/M) Σ_j w_j · || v_θ(X^(τ), τ; C_t, e_l)_j − v_j* ||² ]
v_j* = z_{t+k_j} − ε_j
w_j ∝ max(k_j,1)^0.5  （归一化到均值为 1）
```

**1-NFE 滚动推理：**

```text
x_j = τ_j^start · z̃_{t+k_j} + (1−τ_j^start) · ε_j
ẑ_{t+k_j} = x_j + (1−τ_j^start) · ṽ_θ,j(X, τ^start; C_t, e_l)
τ_j^start = σ_α(1 − (j+1)/M)
```

**Flow-IDM loss：**

```text
L_IDM(φ) = E[ || v_φ(a_t^(s), s; H_IDM, Z_near, w_t, q_t) − (a_t − ξ) ||² ]
a_t^(s) = (1−s)ξ + s a_t,  s∈[0,1]
```

| 符号 | 含义 |
|---|---|
| `t` | 当前决策步 |
| `k_j` | 未来 slot 偏移；近端 1–8，远端按基准设置 |
| `M` | slot 数；LIBERO M=11，RoboTwin M=13，启用 canonicalization 时再加 `k=0` |
| `C_t` | 条件上下文：最近主视角历史 `H_t` + 当前腕部 `w_t` |
| `e_l` | 冻结语言 embedding |
| `τ` | flow time；τ=0 噪声，τ=1 干净特征 |
| `v_j*` | 线性 flow matching 目标速度 |
| `w_j` | 时域权重，随 `k_j` 缓慢增大 |
| `Z_near` | 训练用真值近端未来，推理替换为 `ẑ` |
| `H_IDM` | IDM 读到的最近主视角特征 `z_{t-3:t}` |

**信息探针：**

```text
Î(c; z_{t±k} | R_t) = (1/ln 2) · [ H_CE(c | R_t) − H_CE(c | R_t, z_{t±k}) ]
R_t = (z_{t-3:t}, q_{t-3:t})
```

直觉：这不是“预测越远越难”的普通视频损失，而是用未来 latent 监督任务条件；近端更多承担连续性，远端承担任务/重定位线索。作者的探针显示 90% 饱和时域从 LIBERO Goal 的 `k90=48` 到 RoboTwin 的 `k90=64–96`、MIKASA 的 `k90=256`，因此 slots 采用“密近端 + 稀疏远端”。

## 3. 带数字走一遍：玩具例子

> 以下为**假设算术例子**，不是论文实验；用于验算公式和窗口语义。

假设 `M=3`、`α=13`，训练时抽到 `u=(0.8, 0.4, 0.1)`，按降序对应近到远：

```text
τ = σ_13(u) = u / (13 − 12u)
u=0.8 → 0.8 / (13−9.6) = 0.2353
u=0.4 → 0.4 / (13−4.8) = 0.0488
u=0.1 → 0.1 / (13−1.2) = 0.0085
```

近端 slot 的 τ 更高，即更干净；远端 τ 更低，即更接近噪声。推理起点 `τ_start = σ_13(1−(j+1)/M)`：

```text
j=0: u=1−1/3=0.6667 → τ_start=0.6667/(13−8)=0.1333
j=1: u=1−2/3=0.3333 → τ_start=0.3333/(13−4)=0.0370
j=2: u=1−3/3=0     → τ_start=0
```

再假设某 slot 的干净目标 `z_target=10`、缓存估计 `z̃=8`、一步 velocity 恰好等于目标速度 `v=z_target−ε`。则输出为缓存与目标的凸组合：

```text
j=0: ẑ = 0.1333×8 + (1−0.1333)×10 = 9.7333
j=2: ẑ = 0×8 + (1−0)×10 = 10.0000
```

验算：`0.1333×8=1.0664`，`0.8667×10=8.667`，合计 `9.7334`，与上式一致。含义是近端 slot 保留较多缓存、做小幅细化；远端从近噪声重新读目标。真实模型 velocity 不精确，所以 1-NFE 只是近似。

窗口验算：标准 H=4 历史为 `{t-3,t-2,t-1,t}`，首末跨度 `(4−1)Δt=3Δt`；近端未来为 `{t+1,...,t+8}`，终点距 t 为 `8Δt`。两者不能互换，也不能把动作 chunk 的 16 个控制步称为“16 帧记忆”。

## 4. 工程视角

**仿真离线延迟（B20Z, batch=1, CFG=3, p50，来自 Table 5）：**

| 方法 | 总参数/可训练 | 每决策执行步数 | Decision (ms) | Per Step (ms) |
|---|---|---:|---:|---:|
| SwiftWAM Sync，compiled | 1.23B / 864M | 2 | 50.7 | 25.4 |
| SwiftWAM-Async，compiled | 1.23B / 864M | 2 | 37.5 | 25.7 |
| SwiftWAM Sync，LIBERO | 0.85B / 484M | 2 | 56.1 | 28.0 |
| SwiftWAM-Async，LIBERO | 0.85B / 484M | 2 | 42.9 | 26.8 |
| π0.5，official | ~3B | 5 | 46.9 | 9.4 |
| Fast-WAM，compiled | 12.4B | 10 | 89.5 | 9.0 |
| LiLa-WAM / Rolling-WAM | 0.5B / 12.4B | 6 / 16 | 81.4 / 145.4 | 13.6 / 9.1 |

工程含义：
- **选择短 replanning 换响应性**：SwiftWAM 每步摊销计算 25–29 ms，高于长 chunk 基线的 1–14 ms；它用更短执行步数换闭环反应速度，不能只看总延迟。
- **Async 把 WM 移出关键路径**：仿真中 RoboTwin decision 从 50.7 ms 降到 37.5 ms，LIBERO 从 56.1 降到 42.9 ms；代价是 IDM 使用偏移一帧的缓存计划，论文未单独量化这种滞后对失败的贡献。
- **真实 RTX 4090（24GB）**：3-IDM 版本总参数 0.89B（864M 可训练），未编译 BF16、4-step 为 51.8 ms（7.5 Hz）；1-IDM 版本为 0.63B（610M 可训练），FP8 + torch.compile/CUDA Graphs 为 13.3 ms（15 Hz，2-step）；TensorRT FP8 + cross-step dedup 为 7.5 ms（30 Hz，1-step），p95 8.7 ms。Async WM 更新 19.4 ms，IDM 回复 4.6 ms。
- **内存动机**：论文称 12.4B 视频 WAM 的 BF16 权重约 25GB，单张 24GB 4090 放不下；SwiftWAM 0.63B 是明确面向消费级 GPU 的压缩路线。
- **量化风险**：FP8/TensorRT 提升频率，但论文没有给出同一真实任务上 BF16 与 FP8 的配对成功率；量化精度影响属于未拆解风险。

## 5. 数据与评测

### 5.1 预训练/训练数据与开放范围

- **从零训练的真实含义**：WM 与 Flow-IDM 从随机初始化训练，不使用视频或 VLM 主干预训练；但视觉编码器 DINOv2-S/v3-S 与语言编码器 Flan-T5-Large 是冻结的预训练特征。因此不是“无预训练特征”的端到端从零。
- **WM 是 action-free 的**：WM 只预测未来视觉 latent，不需要动作输入/动作标签；动作标签由下游 Flow-IDM 使用。作者称这为未来扩展到 action-free 视频训练留下接口，但该扩展未在论文中验证。
- **RoboTwin 2.0**：50 任务，每任务 100 Easy + 100 Hard，共 10,000 条评测 episode；训练分 Clean-50、2D（每 demo 3 个离线像素增强副本）、3D（同轨迹重渲染、随机化场景外观，不新增动作轨迹）。
- **LIBERO 家族**：Standard 2,000 episodes；2D 每 demo 4 个增强副本；Synth 约 31k 渲染的 DR、对象重布局、跨任务场景和仅文本复述数据。评测含 Standard、Plus 10,030、四个 PRO 各 6,000、Para 4,092、Para† 2,000、LGX† 1,020。**重要重叠**：`<Synth>` 模型在 Plus、PRO-Pos/Task/Sem、Para/Para†、LGX† 上与合成训练扰动有重叠（Table 2 未列 PRO-Obj），97.1% 的 SwiftWAM-Async 是 `<Synth>` 结果，不是零复述增强结果。
- **MIKASA-Robo-VLA**：14 任务 × 100 episodes，含 5 个可见线索控制变体 GAR-Vis；所有模型共享同一官方评测 seed 流。MME-VLA 是复现的 memory-augmented baseline。
- **训參数/种子**：主表 RoboTwin 与 LIBERO full-scale 模型为 1 seed；LIBERO d=512 消融 2–3 seeds；MIKASA Hist 2 seeds，消融基座 3 seeds。作者报告经验跨 seed 波动约 ±3.5 pp（RoboTwin 50 任务）与 ±10 pp（MIKASA 14 任务）。

### 5.2 仿真评测

| 评测 | 设置与结果 | 对照/解释 | 条件性说明 |
|---|---|---|---|
| RoboTwin C2R `<3D>` | SwiftWAM 78.73% Avg；Async 78.40%；Easy/Hard 85.36/72.10 | π0.5 `<3D>` 63.83%；LiLa-WAM-X 72.64%；GAWM-X 73.61% | 同 3D 重渲染数据；主表单 seed；GE-Act 2.0 85.01% 为 leaderboard 预训练口径，不同训练数据，不能直接说“超过所有” |
| RoboTwin Clean/2D | Clean 47.94%；2D 60.95% | Clean 超 LiLa-WAM 37.50；2D 超 π0.5 58.33 | Clean 协议 50 demos/task；2D 增益有未见第 4 副本泛化检查 |
| LIBERO Para 零增强 | SwiftWAM `<Std>` 80.7%；`<2D>` 82.8% | π0.5 `<Std>` 70.1%；Rolling-WAM 69.7%；Fast-WAM 54.0% | 这是无复述增强设置，与 `<Synth>` 的 97.1% 不能混用 |
| LIBERO Plus/重布局 | SwiftWAM `<Std>` Plus 52.3、PRO-Pos 0.0；`<Synth>` Plus 81.1、PRO-Pos 36.5、LGX† 31.5 | GAWM-S `<Synth>` Plus 91.8；π0.5 `<Synth>` PRO-Pos 68.3 | 重布局仍是弱项；Synth 在 Plus、PRO-Pos/Task/Sem、Para/Para†、LGX† 上与评测扰动重叠（Table 2 未列 PRO-Obj） |
| MIKASA 隐藏线索 | SwiftWAM-Hist DINOv3-S 66.4%；DINOv2-S 54.8%；All-14 51.4% | π0.5 无记忆 14.7%；复现 MME-VLA 21.0% | 55.8M WM；同一 IDM 控制的 full history+far 消融为 59.7%，说明 head-only IDM 与完整 IDM 设置不可混比 |
| 容量/远端 slots | 79.0M far 模型 70.82%，175.5M near-only 64.81%，差 +6.01 pp | 483M 为 76.95%；175.5M 在 2.1 pp 内 | 固定 127M IDM、固定 140k steps × batch 64；IDM 低于 40M 明显掉点 |

### 5.3 真实机器人设置

- 平台：COBOT MAGIC，双 6-DoF Piper 臂 + 夹爪；3 个 phase-locked RealSense D435；30 Hz 命令、120 Hz 线性插值；单张 24GB RTX 4090。
- 模型：Serve 与 Cleanup 用单 IDM 的 0.63B（610M 可训练）SwiftWAM-Async，采用 FP8、2-step RTC、CFG=1；Stacking 用 3-IDM 的 0.89B（864M 可训练）SwiftWAM-Async，采用编译 BF16、4-step RTC、CFG=3。评测为 69 次受控 trial。
- 结果：Conveyor Block Stacking 60.0%（9/15，45 demos）；Serve Cards and Seeds 静态 93.3%（14/15，500 demos）、动态手移 62.5%（20/32）；Bimanual Tabletop Cleanup 85.7%（6/7，261 demos）。
- 解读：真实结果支持“单 4090 可跑闭环”，但任务只有 3 个多阶段桌面操作，动态干扰只测了手部横向移动；不能外推到移动机器人或开放世界。

## 6. 能力与失败模式

**能力**
- 高频闭环：真实部署在 RTX 4090 上达到 15–30 Hz；Async 在仿真中降低 decision latency。
- 小模型可行：容量 sweep 显示 175.5M WM 接近 483M；far slots 使 79M 模型超过 175.5M near-only。
- 语言复述：language-blind IDM + WM 文本 CFG，在零复述增强 LIBERO-Para 达 80.7%。
- 长程记忆：SwiftWAM-Hist 仅替换全 episode 池化历史，在 MIKASA 隐藏线索上 66.4%，明显高于复现 MME-VLA 21.0%。

**失败模式与边界**
- 重布局任务弱：`<Std>` PRO-Pos 0.0；`<Synth>` PRO-Pos 36.5、LGX† 31.5，仍低于部分基线。
- far slots 有饱和：LIBERO 最大 scale `d=1024` 时 near-only 已较强，far-slot 在 PRO-Pos 为 -2.5 pp、LGX† +0.5 pp，说明它更像“替代主干容量”，不是无限增益。
- 记忆依赖完整历史与 far cache：固定 head-only IDM 消融中，去掉 far 后 GAR-Hid 59.7→36.5；Recent-4 + 丢弃 far cache 降到 16.2；非滚动同步推理 All-14 降到 14.6%。
- 真实动态鲁棒性有限：动态手移 62.5%，显著低于静态 93.3%。
- 统计强度：主表 full-scale 为单 seed，RoboTwin 跨 seed 波动约 ±3.5 pp；部分对比差异小于该波动。
- 编码器选择任务相关：DINOv2-S 在 RoboTwin 优于 DINOv3-S，但在 LIBERO 标准集接近；不能把某一编码器写成普适最优。
- canonicalization 有 trade-off：LIBERO Synth 测试时关闭 canonicalization，LGX† 升至 40.1、PRO-Pos 升至 37.3，但 Plus 降到 72.6；部署时需按任务选。

### 6.1 隐含假设

1. 冻结的 compact 视觉特征已保留足够操作语义；端到端微调视觉主干未必必要。
2. 任务条件信息可从未来 latent 的远时域 slots 学到，且 sparse far 足够；但重布局时模型仍可能拉回训练位置。
3. language-blind IDM 会迫使语言信息先落到视觉计划，从而提升复述鲁棒性；这一机制在作者消融中成立，但是否跨任务域成立未知。
4. 全 episode 池化历史可替代专门 memory module；MIKASA 结果支持，但对更长视频、多对象记忆未验证。
5. 单卡 24GB、FP8 与 TensorRT 的延迟优势可复现；论文未给跨 GPU、跨 batch、跨量化精度的系统矩阵。
6. 仿真数据协议与真实机器人任务分布足够接近；真实只测 3 类桌面任务，外推需谨慎。

## 7. 与相关工作对比

| 方法 | 关注点/架构 | 训练方式 | 适用场景 | 论文中的条件性结果 |
|---|---|---|---|---|
| Fast-WAM | 大视频 WAM，预训练视频主干 | 预训练微调 | 大规模先验、较长 chunk | LIBERO Para 54.0%；12.4B，仿真 decision 89.5 ms |
| Rolling-WAM | pretrained WAM，滚动想象 | 预训练 | 视频式未来建模 | Para 69.7%；12.4B，decision 145.4 ms |
| π0.5 | ~3B VLA，强视觉语言先验 | 预训练微调 | 通用 VLA、开放语言 | RoboTwin `<3D>` 63.83%；LIBERO Para 70.1% |
| LiLa-WAM | compact latent WAM | 从零训练、按 suite 训练 | 轻量 latent 规划 | RoboTwin 3D 72.28%；X 72.64%；X2 73.15%；远低于 SwiftWAM 78.73 |
| GAWM-S/X | compact latent WAM | 从零训练 | 轻量 WAM | RoboTwin 3D 72.48/73.61；0.86B GAWM-X2 65.19 |
| MME-VLA | memory-augmented VLA | 复现基线 | 长程记忆 | MIKASA hidden 21.0%，远低于 SwiftWAM-Hist 66.4% |
| SwiftWAM | 从零 WM + language-blind IDM + 滚动多时域 | 冻结特征、随机初始化 WM/IDM | 单卡实时、复述鲁棒、记忆扩展 | RoboTwin 3D 78.73%；Para 80.7%（Std）；MIKASA 66.4%（Hist）；RTX 4090 15–30 Hz |

**面试 Tip**：被问“SwiftWAM 为什么能小”时，不要只说“模型小”；要答：它把未来预测拆成密近端与稀疏远时域，用 1-NFE 滚动缓存降低每步去噪，再把语言从 IDM 中拿掉，让 WM 负责规划、IDM 负责执行。被追问时补一句：far slots 有容量替代效应，在最大 LIBERO scale 会饱和。

## 8. 精读建议

- **值得精读原文的人**：做单卡 WAM/VLA 部署的工程师；研究多时域预测与 far-slot 容量关系的算法研究者；做记忆增强长程操作、关注“无额外 memory head”设计的人。
- **建议章节路径**：先读 §3.1 与 Figure 2（架构和窗口语义）→ §3.3/§4.5/§5.5（Async 与真实延迟）→ §5.1/§5.2（容量、far slots、IDM 大小）→ Appendix A/B（seed、canonicalization、TE、streaming KV）。若只关心结果，先看 Table 1、2、3、5。
- **不值得精读的理由**：如果你主要做十亿级视频预训练、跨本体泛化或移动机器人，本文真实任务范围与跨本体证据不足，读摘要和 Table 1/5 即可。

---

[← Back to Theory](./README.md)

**关键引用**: [SwiftWAM 论文正文](https://arxiv.org/html/2612.29342)（仅此链接作为本文引用来源）