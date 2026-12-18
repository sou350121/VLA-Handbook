# DirectAct：动作专家可以不迭代去噪直接预测动作块 (DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-18
>
> **论文**: DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising
> **链接**: https://arxiv.org/abs/2612.29037
> **核心定位**: 在不改 conditioning backbone 与 action expert 架构的前提下，把 flow-matching 的迭代去噪目标改为对整段动作块的直接监督，用一次 expert 前向替代 10 次调用，并在两个 MoT 架构、两个仿真基准和四个真实任务上验证近似控制性能与推理加速。
>
> 版本说明：本次来源为 arXiv:2612.29037v1 的 HTML 全文（页面标注 2026-12-17），不是官方 PDF；记录未给出 PDF 与摘要不一致的核验结论。候选摘要片段被截断，不能作为完整摘要或补写依据；下文数字与主张只取自 HTML 全文。

## ⚡ 快速判断

| 维度 | 判断 |
|------|------|
| 核心结论 | WAM/VLA 的 action expert 不必迭代去噪；固定零动作内容嵌入直接回归整段 action chunk，N=1 即可接近 10-step FlowMatching。 |
| 适合精读 | 做 VLA/WAM 推理延迟、动作头、实时控制、动作块生成的读者；重点看 §1.2、§2、§4.2、§4.5。 |
| 可以跳过 | 只关心视觉语言预训练、视频生成质量或长期记忆；本文不展开这些。 |
| 落地可行性 | 中高；接口改动小，但需重训 action expert，且多路线演示有风险。 |
| 主要风险 | 同一观测存在多专家路线时确定性回归可能取平均而失败；真实 cylinder insertion 任务有下降。 |

💡 **X-Ray 开场**：动作专家通常用 flow matching 迭代去噪，推理要多次调用 expert。本文发现，把动作内容嵌入置零、时间条件固定为 t=0，并直接监督完整动作块，一次前向即可在多个设置接近 10 步去噪；但当同一场景有多条专家路线时，确定性回归会趋于平均。它的意义是：动作专家架构可保留，去噪循环可删；并不是所有多模态动作分布都因此免费解决。

📍 **研究全景时间线**

```text
[2023] Flow matching / Diffusion Policy 将动作块生成写成迭代去噪或积分
[2025] π0/π0.5 等 VLA、MeanFlow 等少步方法出现
[2026] Fast-WAM、RoboTwin 2.0；DirectAct 在 Fast-WAM 与 π-style VLA 上直接回归 action chunk
        ← 本文位置；局限：多路线、真实任务稳定性、规模化预训练仍未验证
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 模型/设置 | Conditioning backbone | Action expert | 记忆/条件复用 | 训练目标与数据 |
|---|---|---|---|---|
| Fast-WAM / RoboTwin | MoT；Wan2.2-TI2V-5B video backbone | DiT action expert，约 1B 参数，由 backbone 权重插值初始化 | 每个 planning cycle 编码一次；expert 通过 shared attention 访问视频特征，后续调用复用每层 cached K/V；未报告历史帧或长期记忆窗口 | 训练保留 video prediction loss；推理动作条件为当前观察视觉特征；数据为 Fast-WAM 作者发布的预处理 RoboTwin 演示，27,225 条训练轨迹 |
| Fast-WAM / 真实机器人 | 同上 | 同上 | 同上；不能把 cached K/V 当作历史记忆窗口 | 保留 video prediction objective；作者自采 1,000 条 Franka 演示，论文未说明公开 |
| π-style VLA / LIBERO | 基于 π0.5；PaliGemma vision-language backbone | Gemma-300M 配置，由 Gemma attention/feedforward 权重插值 | expert 通过 self-attention 关注 image/text token 前缀；每个 planning cycle 编码一次并复用 cached K/V；无视频预测或历史记忆说明 | 论文未报告 video prediction objective；使用 1,712 条 LIBERO 演示，四套件联合训练 |

> 时序口径：论文的 H 是未来动作块长度，K 是执行前 K 个动作后重规划，N 是每个 chunk 的 action expert 调用次数。它们都不是历史帧数或记忆窗口。来源没有给出历史帧采样间隔，因此不能从 H/K/N 反推 memory window。

### 1.2 关键机制

- **保留架构**：不改 conditioning backbone 与 action expert；保留 positional encoding 与 time conditioning 模块。
- **去掉噪声输入**：将 action projection 后的 action content embeddings 置零；不采样噪声；由于不采样生成时间，时间条件固定为 t=0。
- **直接监督整段动作**：预测器 f_θ 直接输出全部 H 个动作，损失为与演示动作块的回归损失；默认使用 Huber loss（δ=1）。
- **N 与 H/K 解耦**：固定 H 和 K 比较不同 N；10-step FlowMatching 的 N=10 是推理时的 expert 调用次数，不是训练时 10 步。
- **Fast-WAM 仍保留视频预测**：所有 Fast-WAM 变体训练时保留 video prediction objective；这是训练目标，不是已观测历史帧。

⚡ **Eureka Moment**：既然推理只调用一次 expert，就没必要让专家学习沿生成路径的瞬时速度；把单次前向的目标改成整段演示动作块，去噪循环即可删除。

### 1.3 信息流/架构图

```text
当前图像/语言/本体状态 c
        │
        ▼
conditioning backbone：每个 planning cycle 编码一次
        │  缓存每层 K/V
        ▼
action expert
  DirectAct : zero action content + 固定 t=0  →  一次前向输出 a_hat
  FlowMatching: x_t + t 采样，N 次 Euler 调用 →  输出 a_hat
        │
        ▼
a_hat ∈ R^(H × d_a)  未来动作块
        │
        ▼
执行前 K 个动作 → 新观测 → 重新规划
```

## 2. 数学核心

📌 **Napkin Formula**：

```text
DirectAct: a_hat = f_θ(0, 0; c),   L = E[ℓ(a_hat, a)]
```

FlowMatching 路径与训练目标：

```text
x_t = (1 - t) * a + t * ε,  ε ~ N(0, I)
v = ε - a
L_FM = E[ w(t) * ℓ( v_θ(x_t, t; c), v ) ]
x^(i+1) = x^(i) + (t_{i+1} - t_i) * v_θ(x^(i), t_i; c)
```

DirectAct、MeanFlow 与 Endpoint FM：

```text
a_hat = f_θ(0, 0; c)
L_DirectAct = E[ ℓ(a_hat, a) ]

D_t u_θ = (∇_x u_θ) * v + ∂_t u_θ
u_tgt = sg[ v - (t - r) * D_t u_θ ]
a_hat = ε - u_θ(ε, 0, 1; c)   # MeanFlow 单步

L_End = E[ ℓ( v_end_θ(ε, 1; c), ε - a ) ]
a_hat = ε - v_end_θ(ε, 1; c)   # Endpoint FM 单步
```

变量：c 为视觉、语言等条件；a 为演示动作块；H 为预测 horizon；d_a 为有效动作维度；K 为执行前缀长度；N 为每个 chunk 的 expert 调用次数；ε 为高斯噪声；t 为 flow 时间；ℓ 为损失；sg 为 stop-gradient。Fast-WAM 的 FlowMatching 用带权 MSE 速度误差，π-style VLA 用 w(t)=1；DirectAct 与 Endpoint FM 默认 Huber loss（δ=1）。

直觉：FlowMatching 学的是生成路径上的瞬时速度，必须多次积分；DirectAct 让训练目标与“一次前向推理”一致；Endpoint FM 等价于噪声条件残差回归，但噪声与演示独立，最优回归器可以在给定 c 后忽略噪声；MeanFlow 学平均速度，但训练需方向导数，成本更高。

## 3. 带数字走一遍：玩具例子

> 以下为假设的纯算术例子，不是论文新增实验。

假设同一观测 c 下有两个等概率的一维演示 chunk：A=[0, 0]，B=[2, 2]。若确定性回归器被迫输出常数 m，MSE 与 Huber（δ=1）都在 m=1 处取最优：Huber 下 L(1)=0.5，L(0)=0.75，因此预测落在两条路线中点。论文用平均动作重放时，5 个任务中 4 个失败，说明这种中点可能不可执行；这正是 DirectAct 在多路线 Recipe 4 中的风险来源。

时序验算：假设历史采样间隔 Δt=0.1 s，有 K_s=4 个均匀历史采样帧，则首末跨度是 (4-1)×0.1=0.3 s，不是 0.4 s。若从当前参考 t 预测 t+1 至 t+H，H=32，则终点距当前参考是 32×0.1=3.2 s。若执行前 K=24 个动作，则 2.4 s 后重规划；这是执行前缀，不是历史上下文窗口。真实实验报告 30 Hz、H=32、K=16：终点距当前约 32/30≈1.067 s，执行 16/30≈0.533 s 后重规划。论文未报告历史帧窗口，故不构造历史帧记忆长度。

## 4. 工程视角

| 设置 | 10-step FM expert | DirectAct expert | Expert 加速 | Full policy 加速 | 训练 s/update |
|---|---:|---:|---:|---:|---:|
| Fast-WAM / RoboTwin | 73.664 ms | 7.969 ms | 9.24× | 1.98× | 3.196 → 3.195 |
| π-style VLA / LIBERO | 26.177 ms | 3.383 ms | 7.74× | 1.19× | 2.324 → 2.300 |
| Fast-WAM / 真实 | 47.883 ms | 5.056 ms | 9.47× | 1.95× | 1.290 → 1.290 |

来源：论文 Table 7。训练时间是稳态后每个参数更新的中位时间；推理延迟是 batch=1、10,000 次调用的均值，排除编译与预热。仿真延迟在 A100 测，真实控制在 RTX 5090 测；真实实验以 30 Hz 同步推理执行动作，不能把单独延迟直接等同于端到端控制余量。

工程含义：DirectAct 省的是每个 chunk 内 expert 的重复调用，backbone 编码与系统开销仍在，所以 full policy 只快 1.19–1.98×。真实设置 H=32、K=16，意味着每执行 16 个动作重规划一次；DirectAct 每次重规划只需一次 expert 前向，而 10-step FM 需 10 次。cached K/V 是同一 planning cycle 内条件特征复用，不是跨周期历史记忆；连续未来动作块的预测区间也不能当作历史上下文。

## 5. 数据与评测

### 5.1 预训练与初始化

- **Fast-WAM**：用 Wan2.2-TI2V-5B 初始化 video backbone；DiT action expert 约 1B 参数，由 backbone 权重插值初始化；VAE 与 UMT5-XXL 冻结。论文声明两个模型都未使用机器人动作预训练权重；同一设置内各方法共享数据、共享组件初始化与训练预算。
- **π-style VLA**：基于 π0.5；vision-language backbone 用 PaliGemma 预训练权重初始化；action expert 采用 Gemma-300M 配置并由 Gemma 层权重插值初始化；评估使用 EMA 0.999。
- **训练口径**：Fast-WAM/RoboTwin 29,365 updates，batch 1,024，H=32，K=24；π-style VLA/LIBERO 20,000 updates，batch 256，H=10，K=5；真实 Fast-WAM 19,085 updates、12 epochs，batch 256，H=32，K=16。这里 updates 是优化步，epochs 是真实训练轮次，H/K 是时间步设置，不能混用。

### 5.2 仿真评测

- **Fast-WAM / RoboTwin 2.0**：50 个任务，Clean 与 Randomized 两域；主方法对比每任务每域 66 episodes，共 6,600 episodes；积分步数研究 N∈{1,2,4,8,10}，每任务每域 33 episodes；收敛研究在 7,600、15,000、22,600、29,365 updates 的 Clean checkpoint 上测每任务 33 episodes，最终 checkpoint 复用主对比。多路线研究选 5 个任务、3 个训练种子，每配方每任务 200 Clean + 200 Randomized 演示；每任务每域 66 episodes。前缀干预另取每任务每域 20 个场景、3 种前缀，跨 Recipe 3–5、4 个方法和 3 个种子共 21,600 episodes。
- **π-style VLA / LIBERO**：4 个套件、每套件 10 个任务；每任务 episodes 为 Spatial 100、Object 50、Goal 50、Long 100，共 3,000。MuJoCo 3.3.2，256×256 图像，30 个 settling steps，无 action ensembling；控制步上限为 400 或 700。

| 设置 | 方法（N） | 平均成功率 |
|---|---|---:|
| Fast-WAM / RoboTwin | FlowMatching（10） | 91.26% |
|  | DirectAct（1） | 91.03% |
|  | MeanFlow（1） | 79.14% |
|  | Endpoint FM（1） | 88.89% |
| π-style VLA / LIBERO | FlowMatching（10） | 93.48% |
|  | DirectAct（1） | 94.15% |
|  | MeanFlow（1） | 94.65% |
|  | Endpoint FM（1） | 90.18% |

来源：论文 Table 1、Table 2。RoboTwin 上 DirectAct 比 10-step FM 低 0.23 个百分点；LIBERO 上落后 MeanFlow 0.50 个百分点、领先 10-step FM 0.67 个百分点。Step 消融显示：固定 FM 权重时，1-step 仅 79.06%，4-step 为 90.61%，说明“少步”本身并非重点，关键是训练目标与单次推理对齐。

### 5.3 真实机器人设置

Franka 机器人，4 个任务，共 1,000 条演示：bracket flipping 200、cylinder insertion 200、basket loading 400、block stacking 200。输入为主相机与腕部相机图像、本体状态和语言指令，输出 8 维动作；训练 12 epochs；每任务评测 50 trials，共 200 trials；H=32、K=16，30 Hz，同步推理，单 trial 限时 120 s。

| 任务 | FlowMatching | DirectAct |
|---|---:|---:|
| Bracket flipping | 37/50 | 43/50 |
| Cylinder insertion | 50/50 | 41/50 |
| Basket loading | 42/50 | 45/50 |
| Block stacking | 50/50 | 48/50 |
| 平均 | 89.5% | 88.5% |

来源：论文 Table 6。真实任务上没有报告 MeanFlow 与 Endpoint FM 的结果，不能作三方法真实对比。

## 6. 能力与失败模式

**能力**：在两种 MoT 架构、两个仿真基准、四个真实任务上，DirectAct 以 N=1 达到接近 10-step FlowMatching 的闭环成功率；训练时间 per update 基本持平；RoboTwin 上早期收敛更快，15,000 updates 时 Clean 成功率 88.24%，高于 FM 的 83.52% 与 Endpoint FM 的 80.73%。当每个场景只演示一条路线时，DirectAct 在多路线 Recipe 1、2 排名第一，Recipe 3/5 分别落后 FM 1.11、0.76 个百分点。

**失败模式**：同一观测下同时演示多条路线时，Recipe 4 中 DirectAct 平均成功率 75.25%，FM 为 90.56%；block stacking 从 Recipe 5 的 95.96% 降到 Recipe 4 的 60.35%。专家前缀干预可收窄差距：Recipe 4 中 DirectAct 从 74.00% 提到 91.42%，12 个专家动作带来 9.42 个百分点增益。真实任务中 cylinder insertion 从 50/50 降到 41/50，说明精确对准仍是弱项。多路线分析仅覆盖 Fast-WAM 与 5 个 RoboTwin 任务，不能外推到所有 VLA。

### 6.1 隐含假设

- 演示在给定观测下近似单一路线；若路线分歧大，确定性回归可能输出不可执行的平均动作。
- 单次前向足以表达动作块条件分布；大规模机器人预训练、跨具身迁移、复杂长时任务尚未验证。
- 保留原 action expert 架构；作者也指出，为单次预测简化 expert 可能进一步降本，但本文未做。
- 评测以闭集基准、固定任务与有限真实 trial 为主；主结果并非所有设置都给出多随机种子。
- 没有历史帧窗口证据；Fast-WAM 的 video prediction 是训练目标，不能当作已观测历史帧或记忆机制。

## 7. 与相关工作对比

| 方法/路线 | 核心做法 | 动作生成调用 | 训练目标 | 适用/限制 |
|---|---|---|---|---|
| FlowMatching 10-step | 从噪声迭代积分速度场 | N=10 | 瞬时速度 | 强基线，但每个 chunk 多次 expert 调用 |
| DirectAct | 零动作内容嵌入，固定 t=0 | N=1 | 直接回归整段动作块 | 省 expert 调用；多路线同观测时可能取平均 |
| MeanFlow | 学区间平均速度 | N=1 | 平均速度 + 方向导数 | LIBERO 最好；RoboTwin 与 1-step FM 接近 |
| Endpoint FM | 只在噪声端点训练 | N=1 | 端点速度/噪声条件残差回归 | 单步；RoboTwin 低于 DirectAct |
| OpenVLA-OFT / Light-WAM | 相关工作已探索并行或查询池化动作回归 | 论文未在同条件对比 | 直接回归 | 条件 backbone、监督与数据不同，不能直接当作本文同条件基线 |

**面试 Tip**：被问“DirectAct 是否说明去噪没用”，可答：它证明的是在所测两个 MoT 架构与任务中，action expert 可直接回归动作块，省掉每个 chunk 的重复 expert 调用；不是普适否定生成式动作建模。关键限定是多路线同观测会取平均、真实对准任务仍有下降，且 full policy 还受 backbone 成本约束。

## 8. 精读建议

- **值得精读原文的人**：做 VLA/WAM 推理优化、动作头替换、实时控制与动作块生成的工程师；研究多路线演示对确定性策略影响的研究者。
- **建议章节路径**：先读 §3.2 与 §4.2，确认机制与主结果；再看 §4.5 的延迟口径；然后读 §4.3 的 Recipe 4/5 与 Table 5，理解多路线失败模式；最后看 §5 的限制。
- **不值得精读的理由**：若只关心视频生成质量、长期记忆或大规模预训练，读摘要与 Table 1、2、7 即可。

---

[← 返回理论索引](./README.md)

关键引用：[DirectAct 论文](https://arxiv.org/abs/2612.29037) | [HTML 全文](https://arxiv.org/html/2612.29037)