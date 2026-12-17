# 从状态到转移：重访 World-Action Models 中的表征对齐 (From States to Transitions: Revisiting Representation Alignment in World-Action Models)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-17
>
> **论文**: From States to Transitions: Revisiting Representation Alignment in World-Action Models
> **链接**: https://arxiv.org/abs/2612.24271
> **核心定位**: 针对 WAM 的像素级未来预测会把动作引起的视觉变化与场景外观纠缠在一起的问题，DRAWAM 用冻结 UniLAM 提供的 latent action 转移目标来对齐动作流 query；在作者评测中，LIBERO 达到 98.7%，LIBERO-Plus 达到 83.7%，比 Fast-WAM-Joint 高 9.7 个百分点。

> 版本说明：本文依据 arXiv HTML v1（2612.24271v1，2026-12-15）全文。候选摘要片段在 “may still retain irrelev” 处截断，仅作索引；本文的机制与数字以 HTML 正文和完整摘要为准。来源记录未给出“官方 PDF 与元数据摘要不一致”的已验证结论；若后续 PDF 与当前全文冲突，应只以已验证身份的 PDF 正文为证据。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 作者提出“动态表征对齐”：不监督策略去对齐未来静态特征，而用观测对的低维 latent action 转移目标做余弦对齐；在 LIBERO-Plus 上，DRAWAM 83.7%，Fast-WAM-Joint 74.0%。 |
| 适合精读 | 做 WAM/VLA 表征监督、视觉分布偏移鲁棒性、latent action teacher 设计的读者，重点看 §3.2–3.4 与 §4.4。 |
| 可以跳过 | 只关心真实机器人通用部署或运动规划理论的读者，这篇距离中等；真实实验仅 UR5 两个 pick-and-place 任务。 |
| 落地可行性 | 中：两阶段训练、教师冻结、部署不需要 UniLAM；但未报告延迟/显存、代码尚未验证开放，真实任务域较窄。 |
| 主要风险 | LIBERO-Plus 改写了官方评测的指令拼接方式；消融存在类别权衡；真实机器人只测光照与纹理两类 shift。 |

💡 **X-Ray 开场**
这篇论文解决的是：World-Action Model 用像素级未来预测训练时，动作造成的视觉变化会和背景、光照、纹理混在一起，导致控制对外观变化脆弱。作者发现：把策略对齐到“未来状态特征”仍会保留无关背景；更有用的是对齐“从当前观测到未来观测发生了什么变化”的低维转移表示。对 VLA 研究者而言，这意味着监督信号应从“未来看起来是什么样”转向“动作相关动态是什么样”，但低维瓶颈是否会丢掉控制细节，仍需按任务验证。

📍 **研究全景时间线**

```
2023 LIBERO 基准 → 2024 OpenVLA / π0 等 VLA → 2025 LIBERO-Plus、DINOv3、DA3
→ 2026 Fast-WAM → [本文 2026-12-15] ← 当前位置
局限：真实机器人仅 UR5 两任务；未见跨机器人/跨具身真实验证
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模型/模块 | 核心职责 | 训练/推理差异 | 时序/记忆边界 | 归属与开放范围 |
|---|---|---|---|---|
| **UniLAM（教师）** | 从观测对 `(o_t, o_{t+Δ})` 编码共享 32 维转移码，条件于当前帧特征重建未来语义/几何特征，并预测本体状态变化 | 先单独预训练，再冻结；策略训练只取其后验均值 `z̄`，不传梯度 | 使用训练时记录到的观测对；不是部署时的历史窗口，也不是未来预测窗口 | 本文提出的教师模型；正文未给预训练数据来源/规模；代码未提供已验证仓库 |
| **DRAWAM** | 在 Action DiT 的动作流前置可学习 queries，对齐冻结 UniLAM 的转移目标 | 训练 `L_FM + L_align`；部署保留 queries，不需要 UniLAM 或未来观测 | 论文 LIBERO 配置：32 步动作 chunk、`Δ=4`，每相机 8 个区间、两相机 16 个 target；query 只 attend 当前帧视觉 `v0` | 本文方法，基于 Fast-WAM 框架与 Wan2.2-5B；作者称代码将发布，尚无已验证仓库 |
| **DRAWAM-uncond** | DRAWAM 的 action-only 推理变体，类比 Fast-WAM 的直接动作去噪 | 采用同一动态对齐设计；部署只做动作去噪 | 与 DRAWAM 共享对齐设计；正文未逐变体重列全部时序参数 | 本文变体；不是“无监督”，而是 condition 方式不同；开放状态同上 |
| **Fast-WAM** | 外部基线，直接生成动作，不在部署时显式生成未来视频 | 无动态转移对齐 | 具体动作 chunk/时序细节本文未逐项展开 | 外部论文基线；本文未给其代码仓库 |
| **Fast-WAM-Joint** | 外部基线，联合去噪未来视觉 latent 与动作 | 无动态转移对齐 | 联合视觉-动作推理；不能把 DRAWAM 的对齐窗口归给它 | 外部论文基线；DRAWAM 的直接对照 |
| **对齐消融变体** | 静态 DINO/DA3 未来特征、DINO-LAM、DA3-LAM、光流、Dual、Uni-Latent 等 | 作者称这些表征对齐变体均遵循 Fast-WAM-Joint 范式并采用相同训练设置 | 同属 LIBERO/LIBERO-Plus 消融；各自 target 不同，不能合并属性 | 受控消融；数据开放状态同论文 |

> 关键归属：DRAWAM 与 DRAWAM-uncond 的“转移对齐”来自本文；Fast-WAM 与 Fast-WAM-Joint 是外部基线，本身不带 UniLAM 对齐。UniLAM 是冻结教师，不是部署时必须运行的模块。DRAWAM 没有声明显式历史记忆或循环状态；其 query 只读当前帧视觉，未来 chunk 是预测/执行区间，不是历史上下文或记忆窗口。

### 1.2 关键机制 (Key Mechanism)

- **把监督从“未来状态”改为“状态转移”**：静态未来特征描述某一时刻的场景，仍含背景；动态目标 `z̄` 由 `o_t` 与 `o_{t+Δ}` 的观测对产生，强调变化。作者在表 5 报告：DINO 静态未来特征平均 OOD 79.7%，DINO latent action 80.8%；DA3 静态 77.9%，DA3 latent action 79.5%。
- **动作流中的可学习 query**：每个“相机–区间”分配一个 query，加入动作 token；query 可 attend 当前帧视觉 `v0`，并与动作 token 双向交互。共享线性头把最终 hidden state 投影成 `ẑ`，与冻结 `z̄` 做余弦对齐。
- **教师 UniLAM 融合语义与几何**：DINOv3 提供语义特征，DA3 提供几何特征；QFormer-style 编码器用单个 aggregation query 读两帧、两模态，输出对角高斯后验；两个 modality-specific AdaLN Transformer decoder 以同一 `z` 和当前帧特征重建未来特征；辅助头用 `z` 与当前本体状态预测末端状态变化。
- **训练与部署解耦**：UniLAM 只用于构造训练 target；策略训练用记录到的观测对计算 `z̄`，不反传教师梯度。部署时 queries 仍在策略中，但 UniLAM、记录的未来观测都不需要。作者称同一对齐设计支持 action-only 与 joint video–action 两种推理。
- **重要时序澄清**：`o_t` 是当前观测；`o_{t+Δ}` 是训练 target 构造中的未来端点，来自已记录观测对；它不是部署时可用的未来帧。对 LIBERO 配置，32 步动作 chunk 配合 `Δ=4` 得到每相机 8 个相邻采样区间、两相机 16 个 target。这里的 32 步是未来动作预测/执行区间，不是历史记忆窗口；不能把它推广为所有实验共有的记忆长度。

⚡ **Eureka Moment**：不要把策略对齐到“未来看起来是什么样”，而是对齐到“从当前观测到下一采样观测发生了什么变化”的低维 latent action。

### 1.3 信息流/架构图 (Flow / Diagram)

```
阶段 1：UniLAM 教师预训练（随后冻结）
(o_t, o_{t+Δ}) -> DINOv3 语义特征 + DA3 几何特征
             -> QFormer-style encoder -> μ, σ -> 32维转移码 z
             -> 两个 decoder：以当前帧特征 + z 重建未来语义/几何特征
             -> 辅助头：z + 当前本体状态 -> 末端状态变化
策略对齐 target：z̄ = μ(o_t, o_{t+Δ})

阶段 2：DRAWAM 策略训练
o_t + 语言指令 -> 当前帧视觉 tokens v0 ─────────────┐
动作 token（加噪）+ 可学习 query（每相机-区间一个）─┴-> Action DiT
                                                         ├-> ẑ -> L_align = 1 - cos(ẑ, z̄)
                                                         └-> 动作/视频 flow loss
约束：query 只 attend v0；query 与动作 token 双向交互；未来视觉 latent 不作为 query 的输入

部署
o_t + 语言指令 -> 策略（queries 保留）-> 动作 chunk
不需要：UniLAM、记录的未来观测、未来帧端点
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```
L_policy = L_FM + λ_align · E[1 - cos(ẑ, z̄)]
```

先给目标：让动作流的 query 预测“观测转移”的 latent 方向，同时保留原有 flow-matching 生成目标。核心公式如下：

```
Flow matching:
x_τ = (1 - τ)x0 + τx1
L_FM = E[ || v_θ(x_τ, o_t, l, τ) - (x1 - x0) ||₂² ]

动态转移 target:
z̄ = f_LAM(o_t, o_{t+Δ}) = μ_φ(o_t, o_{t+Δ}),  z̄ ∈ ℝ^32

query 预测与对齐:
ẑ^τ = W h^τ + b
L_align = E[ 1 - cos(ẑ^τ, z̄) ]

UniLAM 预训练:
L_LAM = L_recon^sem + L_recon^geo + λ_KL L_KL + λ_aux L_aux
F̂_{t+Δ}^m = D_m(F_t^m, z),  m ∈ {sem, geo}

策略总目标:
L_policy = L_FM + λ_align L_align
```

变量说明：

- `o_t`：当前观测；`o_{t+Δ}`：训练 target 中的未来端点，来自记录观测对。
- `Δ`：观测对间隔；论文 LIBERO 配置取 `Δ=4`。
- `z`：UniLAM 预训练时从高斯后验采样的 32 维 code；`z̄=μφ`：策略对齐使用的确定性后验均值。
- `h^τ`：动作流 query 在 flow noise time `τ` 的最终 hidden state；`ẑ^τ`：线性头输出的预测。
- `L_FM`：动作/视频专家的 flow-matching 损失组合；`L_align`：对所有有效 query–target 对、样本、采样噪声与 flow noise time 平均的余弦损失。
- `F_t^m`、`F̂_{t+Δ}^m`：当前帧与预测未来帧的语义/几何教师特征。
- `L_KL`、`L_aux`：后验 KL 正则与本体状态变化辅助损失。

直觉：`L_align` 不要求重建未来像素，只要求 query 预测的 32 维方向靠近冻结教师的转移方向。低维瓶颈被作者视为“过滤静态外观”的信息瓶颈；但这是作者的设计主张，是否保留所有控制相关信息取决于任务。

> 符号约定：正文未给出 `λ_align`、`λ_KL`、`λ_aux` 的具体数值；不能据此复现完整训练配置。另需区分：`z` 是教师训练时的随机采样码，`z̄` 是策略对齐时的确定性 target。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下均为**假设示意**，不是论文实测数据；用于验算目标与时序定义。

**A. 余弦对齐损失验算**

假设一个 query 的 target 与预测分别为二维示意向量（实际论文为 32 维）：

```
z̄ = (1, 0)
ẑ = (0.8, 0.6)
||ẑ|| = sqrt(0.8² + 0.6²) = 1
cos(ẑ, z̄) = 0.8×1 + 0.6×0 = 0.8
L_align_single = 1 - 0.8 = 0.2
```

再假设 16 个 query–target 对中，12 个余弦为 0.90，4 个为 0.80：

```
12 × (1 - 0.90) = 1.2
4  × (1 - 0.80) = 0.8
总损失 = 2.0
平均 L_align = 2.0 / 16 = 0.125
```

验算成立。这里只演示损失平均方式；实际论文会对样本、噪声与 flow noise time 继续平均。

**B. 时序跨度验算**

假设采样帧间隔为 4 步，取 `K=9` 个采样帧：

```
采样帧：t, t+4, t+8, ..., t+32
首末跨度 = (K - 1) × Δ = (9 - 1) × 4 = 32 步
相邻区间数 = K - 1 = 8
两相机 => 8 × 2 = 16 个 query–target 对
```

若动作 chunk 从 `t+1` 预测到 `t+H`，且每动作步为 1 步，`H=32`：

```
终点距当前参考 t = H × 1 = 32 步
```

这与上面的 32 步首末跨度是同一数值，但含义不同：一个是采样帧首末跨度，一个是未来动作 chunk 的终点距离。二者都不是“历史上下文窗口”或“记忆长度”。此例也说明：连续未来 chunk 的预测区间不能直接当作已观测历史帧或记忆机制。

## 4. 工程视角 (Engineering View)

- **训练阶段多一个教师，部署阶段不背教师**：UniLAM 要先训练后冻结；策略训练时从记录观测对计算 `z̄`，不反传教师梯度。工程上可分析为“可离线缓存 target”的候选方案，但论文未明确是否缓存，不能当作已实现优化。
- **动作流多出 query tokens**：每相机–区间一个 query，LIBERO 配置下两相机共 16 个 query；每个输出 32 维。相对视频 DiT 主干，这部分参数/计算疑似较小，但论文未给吞吐、延迟、显存数字，需实测。
- **两种部署形态**：DRAWAM-uncond 走 action-only，类比 Fast-WAM；完整 DRAWAM 走 joint video–action 去噪，类比 Fast-WAM-Joint。Joint 需要联合去噪未来视觉 latent 与动作，通常比 action-only 更重；这是架构含义，不是论文报告的延迟结论。
- **模块边界**：部署只需策略本身；UniLAM、未来观测都不需要。但 query 仍在策略中，因此推理时仍有 query 与动作 token 的双向交互。
- **记忆边界**：DRAWAM 没有声明显式历史记忆；query 只 attend 当前帧 `v0`。不能因为动作 chunk 覆盖未来 32 步，就推断模型有 32 步历史记忆或 32 步上下文窗口。
- **控制频率/重规划**：论文未报告动作执行频率、重规划周期或动作 chunk 的执行方式；不能仅从 `H=32` 推出控制频率。
- **可复现性风险**：正文未列出 `λ_align`、`λ_KL`、`λ_aux` 数值、UniLAM 预训练数据与训练步数；作者称代码将发布，但当前没有已验证仓库。工程落地前需补齐这些配置。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与策略训练

- **UniLAM 预训练**：论文正文描述了条件未来特征重建、KL 与辅助损失，并说明 DINOv3/DA3 特征作为教师；但**未说明 UniLAM 预训练数据来源、规模、配比、训练轮次或步数**。此项应标为待补，不能自行补写。
- **策略训练**：LIBERO 使用标准演示数据：4 个 suite，每 suite 10 个任务、500 条专家演示，共 40 个任务、2,000 条演示。模型在 8 张 NVIDIA H100 上训练，有效 batch size 为 64；论文未报告训练步数/轮次。
- **模型底座**：作者称所有模型变体都基于预训练 Wan2.2-5B VideoDiT；DRAWAM 基于 Fast-WAM 框架。
- **数据开放范围**：论文未提供已验证的代码仓库或权重链接，只写“Code will be released”。不能假定当前已开放。

### 5.2 仿真评测

| 评测 | 训练设置 | 评测条件与单位 | 关键结果（论文实测） |
|---|---|---|---|
| **LIBERO** | 标准 LIBERO 演示训练 | 每任务 50 rollouts；每 suite 500 rollouts；每 seed 2,000 rollouts | DRAWAM 总体 98.7%，Fast-WAM-Joint 98.0%；Long suite 98.6% vs 95.6%（+3.0pp）。DRAWAM-uncond 97.7%，Fast-WAM 97.6% |
| **LIBERO-Plus** | 标准 LIBERO 训练，不在扰动数据上额外训练 | 7 类扰动：相机、机器人初始状态、语言、光照、背景、图像噪声、布局；每 seed 10,030 episodes，报告两 seed 平均 | DRAWAM 83.7%，Fast-WAM-Joint 74.0%（+9.7pp）；DRAWAM-uncond 79.8%，Fast-WAM 71.8%（+8.0pp）。DRAWAM 相对 Joint：背景 +16.2pp、噪声 +19.8pp、相机 +10.7pp、光照 +7.0pp、布局 +5.1pp、机器人 +4.9pp、语言 +3.9pp |
| **RoboTwin 2.0 clean→random** | 在 clean 环境训练，不额外 fine-tune 到随机环境 | 随机环境含场景杂乱、光照、背景纹理、桌面高度变化；论文未给出评测 episode 数 | FastWAM+DRAWAM：clean 77.8→79.8，random 1.9→3.6；LingBot-VA+DRAWAM：clean 81.2→82.0，random 29.8→37.4（+7.6pp） |

**关键评测条件**：LIBERO-Plus 官方脚本会把扰动参数附加到语言指令；本文改为：非语言类别使用原始任务指令，语言类别使用改写后的指令。这个改动影响可比性，解读 83.7% 时应记住该设置。

### 5.3 真实机器人设置

- **平台与任务**：6-DoF UR5；两个 pick-and-place：香蕉放到绿色盒子、橙子放到白色盒子。
- **训练数据**：每任务 80 条 kinesthetic 演示，标准实验室条件：普通白光、纯蓝桌面。
- **评测条件**：正常；两种未见光照（关顶灯，改用强蓝/紫 LED）；两种未见纹理（红白条纹布、黑白条纹布）。不做额外 fine-tune。
- **评测单位**：每任务、每条件 20 rollouts；报告两任务平均。因此每个条件对应 40 次 rollout 的两任务平均，而不是每个条件只有 20 次总试验。
- **实测结果**：光照条件平均：Fast-WAM-Joint 54.2%，DRAWAM 81.7%；正常 85.0% vs 92.5%，蓝光 45.0% vs 82.5%，紫光 32.5% vs 70.0%。纹理条件平均：Fast-WAM-Joint 51.7%，DRAWAM 81.7%；正常 85.0% vs 92.5%，Cloth A 32.5% vs 75.0%，Cloth B 37.5% vs 77.5%。这些是作者表 4 的实测数字，但只覆盖两个任务和两类视觉 shift。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么（在作者评测范围内）**

- 在标准 LIBERO 上保持与直接基线相当或更高的 ID 成功率，并把 LIBERO-Long 从 95.6% 提到 98.6%。
- 在 LIBERO-Plus 的多个视觉扰动类别上提升零样本 OOD 成功率，尤其是背景与图像噪声；作者表 2 显示相对 Fast-WAM-Joint 分别 +16.2pp 与 +19.8pp。
- 在 UR5 两个任务上，对未见蓝/紫光照和两种条纹纹理保持比 Fast-WAM-Joint 更高的成功率。
- 作者称同一对齐设计支持 action-only 与 joint 两种推理；RoboTwin 上还在 FastWAM 与 LingBot-VA 两种骨干上报告提升。

**不能夸大的地方**

- 真实机器人只测 UR5、两个 pick-and-place、每条件每任务 20 rollouts；不能外推到其他机器人、移动操作、人形或更复杂任务。
- RoboTwin 的 random 成功率绝对值仍低：FastWAM+DRAWAM 3.6%，LingBot-VA+DRAWAM 37.4%；说明领域随机化下仍脆弱。
- 消融并非所有类别都最优：UniLAM 的 LIBERO-Plus 平均最高，但相机 67.0% 低于 DA3 静态特征 71.4%、DA3-LAM 69.2%；机器人初始状态 83.5% 低于 DINO-LAM 89.7%、DA3-LAM 90.3%。因此“UniLAM 全面提升”不成立，应说平均提升伴随类别权衡。
- 论文未报告延迟、吞吐、显存、训练步数、控制频率；工程落地需要补测。

### 6.1 隐含假设 (Hidden Assumptions)

1. **转移瓶颈假设**：假设 32 维 `z̄` 能保留控制相关信息，同时丢弃背景/光照等外观。低维压缩也可能丢掉细粒度接触、遮挡或小物体状态；论文未系统验证信息损失边界。
2. **当前帧足够预测转移**：query 只读当前帧 `v0`，却被要求预测与未来观测对的教师转移。若关键动态依赖历史、相机外信息或不可观测状态，这个条件可能不成立。
3. **教师稳定性假设**：UniLAM 的 DINOv3/DA3 特征在高 OOD 下仍稳定。作者只报告了一个受控蓝色色偏下的表示稳定性，不能代表所有 shift。
4. **余弦方向足够**：`L_align` 只约束方向，不直接约束幅度；假设教师 latent 的语义方向比尺度更重要。
5. **单模态教师融合假设**：共享瓶颈前融合语义/几何优于分别对齐；作者表 5 中 Dual 反而较低，但其原因只是作者提出的可能解释，未完全排除优化超参因素。
6. **评测协议假设**：LIBERO-Plus 改写了语言指令的注入方式；不同方法是否完全同一协议、是否影响相对排序，需要外部复现确认。
7. **部署独立性假设**：训练用 `z̄` 来自观测对，部署不需要未来观测；这假设策略已把转移目标蒸馏进 query–动作交互，而非依赖教师在线纠正。

## 7. 与相关工作对比 (Comparison)

| 方法/变体 | 关注点 | 架构/监督 | 训练与推理 | 适用场景/局限 |
|---|---|---|---|---|
| **Fast-WAM** | 不在测试时显式想象未来视频，直接动作生成 | 动作生成；无动态转移对齐 | Action-only 推理 | 直接对照 DRAWAM-uncond；不是本文对齐方法 |
| **Fast-WAM-Joint** | 联合未来视觉 latent 与动作去噪 | 视频–动作联合；无动态转移对齐 | Joint 推理 | DRAWAM 的直接对照；OOD 更易受外观影响（作者主张） |
| **DRAWAM-uncond** | 在 action-only 范式中加入动态转移对齐 | 可学习 queries 对齐 UniLAM `z̄`；无显式未来视频生成 | 部署不需要 UniLAM | LIBERO 97.7%、LIBERO-Plus 79.8%（表 1/2） |
| **DRAWAM** | 在 joint 范式中加入动态转移对齐 | 同上的转移对齐 + 联合视觉/动作 flow | 部署不需要 UniLAM/未来观测 | LIBERO 98.7%、LIBERO-Plus 83.7%；真实任务仅 UR5 两任务 |
| **静态未来特征对齐** | 对齐未来 DINO/DA3 特征 | 高维静态未来表示，仍可能含背景 | 受控消融，基于 Fast-WAM-Joint | 表 5：DINO 79.7%、DA3 77.9%（OOD 平均） |
| **单模态 latent action** | 只用语义或几何动态 | DINO-LAM 或 DA3-LAM；单目标 | 受控消融 | DINO-LAM 80.8%、DA3-LAM 79.5%；各有类别优势 |
| **Optical flow** | 用光流作为运动监督 | 动态运动目标 | 受控消融 | OOD 平均 79.4%；噪声类别 72.7%，低于 UniLAM 90.9% |
| **Dual latent action** | 同时对齐语义与几何两个转移目标 | 双目标，不经共享瓶颈 | 受控消融 | OOD 平均 76.4%，低于单模态；作者猜测优化困难 |
| **Uni-Latent Action（UniLAM 对齐）** | 共享瓶颈融合语义和几何转移 | 单一 32 维共享 latent action；冻结教师 target | 本文完整设计 | OOD 平均 83.7%，但相机/机器人等类别并非全部最高 |

**面试 Tip**：被问“为什么静态语义或深度特征不够？”可答：论文的核心不是“静态特征完全没用”，而是静态未来特征仍可能保留任务无关背景；表 5 中动态 DINO/DA3 相对各自静态特征平均 OOD 分别 +1.1/+1.6pp，但最大提升来自共享瓶颈 UniLAM，而且存在类别权衡，不能简单说动态对齐全面胜出。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：
  1. 做 WAM/VLA 表征监督设计的研究者：重点看 §3.2–3.4 的 query 对齐、UniLAM 预训练与两阶段目标。
  2. 关心视觉分布偏移下机器人控制鲁棒性的工程师：重点看 §4.2–4.3 的 LIBERO-Plus 与真实机器人设置。
  3. 想复现 latent action teacher 的读者：重点看 §3.3 与 §3.4，但需注意正文未给关键系数与预训练数据。
- **建议章节路径**：先读 §1.2–1.3 建立信息流 → 再读 §2 与 §3 的公式/玩具例子 → 接着看 §4.4 消融，理解“动态 vs 静态”“单一 vs 融合”的实际差异 → 最后读 §5–6 的评测条件与局限；相关工作可跳读。
- **不值得精读的理由**：如果不做机器人学习、不关心 WAM 表征监督，或只需要一个通用 VLA 综述，读摘要与 §4 表格即可；如果核心需求是跨机器人真实部署，本文的真实证据不足，需另找多平台验证。

---

[← Back to Theory](./README.md)

关键引用：[From States to Transitions: Revisiting Representation Alignment in World-Action Models](https://arxiv.org/abs/2612.24271)