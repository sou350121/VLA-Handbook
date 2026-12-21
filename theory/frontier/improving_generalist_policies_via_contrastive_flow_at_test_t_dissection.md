# 测试时对比流：让通用策略的动作跟上它已经看见的目标 (Improving Generalist Policies via Contrastive Flow at Test-Time)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-21
>
> **论文**: Improving Generalist Policies via Contrastive Flow at Test-Time
> **链接**: https://arxiv.org/abs/2612.27445
> **核心定位**: 冻结的通用机器人策略已经在 text-to-vision attention 中定位到动作相关区域，但动作仍受训练场景行为先验支配；ContrastFlow 在测试时用策略自身 attention 构造“去掉关键视觉证据”的负参考，并在 flow 积分中放大速度差，无需重训或辅助模型。

**版本说明**：本文依据 arXiv:2612.27445v1 的 HTML 全文（页面标注 2026-12-16）撰写；候选摘要字段是截断片段，未用于补写正文主张。未发现来源记录表明需要以 PDF 覆盖摘要；文中数字均取自 HTML 正文、表格与图注。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 策略的 attention 已“看见”新目标，动作却仍指向训练位置；测试时对比“原观测速度”和“mask 掉高 attention 视觉 token 后的速度”，可把动作拉回当前视觉证据。 |
| 适合精读 | 做 VLA 测试时适配、flow-based action expert 部署、OOD/行为先验与视觉 grounding 分析的人；重点看 §3 和 §4.2–4.5、§5。 |
| 可以跳过 | 只关心从零训练新 VLA，或部署环境无法提取 attention 的黑盒 API 用户；读摘要即可。 |
| 落地可行性 | 中高：不改权重、不引入辅助模型，真实机器人用 batched pass 和自定义 Triton kernel 后延迟接近 base；但需能读取 text-to-vision attention 并调 ω、ρ。 |
| 主要风险 | attention 定位错误或 mask 比例过大时失效；真实机器人仅单 7-DoF 臂、四个任务，样本量有限，高速动态与力/触觉场景未测。 |

💡 **X-Ray 开场**：论文问的是：为什么策略在物体换位后仍把动作发到旧位置？作者发现 text-to-vision attention 其实已经跟着新目标走，问题在于动作对这些区域“条件化不足”。对 VLA 研究者而言，这意味着不必为每个新场景重训：策略自身的 attention 就是可用的测试时引导信号。

📍 **研究全景时间线**

```
[2023] Flow matching / rectified flow 成为连续动作生成基础
   → [2025] π0.5 等 VLA 与 LIBERO-PRO 位置交换评测出现
   → [2026] ACG/PCD/TAG 等测试时引导并行；本文 ContrastFlow
            （arXiv:2612.27445v1, 2026-12-16）
   → 局限：真实机器人仅 xArm7 四任务；未覆盖高速动态/力控
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

**方法组件**

| 模块 | 输入 → 输出 | 训练/推理差异 | 关键说明 |
|------|-------------|---------------|----------|
| vision-language tower | 图像 I、指令 L → 视觉/文本 token 隐状态 C，以及 text-to-vision attention α | 冻结，不训练 | C 是当前观测编码，不是历史记忆 |
| action expert v_θ | 噪声动作 chunk A^τ、flow time τ、C、机器人状态 q → 速度场 | 冻结 | flow matching 生成未来动作 chunk |
| attention scorer M | α → 每视觉 token 的注意力分数 M | 每 replanning step 计算；真实机器人用上一步缓存 | 固定层 ℓ*，平均 heads 与 instruction tokens，再过 sink filter |
| masked branch | 将 top-ρ 高注意力视觉 token 的输入 embedding 置零 → I_- | 与原始分支同一 A^τ、τ | 得到负参考速度 v_- |
| guidance | v + ω·(v - v_-) | 推理时，无额外训练 | ω=0 退化为原策略 |

**模型归属（逐模型，不合并属性）**

| 模型 | 架构（论文归类） | 论文给出的细节 | 数据/权重开放范围 | 记忆机制（论文描述） |
|------|------------------|----------------|--------------------|----------------------|
| π0.5 | VLA | VLM backbone（论文举例 PaliGemma）+ transformer flow-matching action expert；RoboLab-120 仿真用 π0.5-DROID zero-shot，LIBERO-PRO 的模型设置正文未明确，真实机器人用 π0.5 | 正文未说明 | 未描述；ContrastFlow 不用历史记忆 |
| Cosmos3 | world action model (WAM) | DiT generator 联合去噪未来视频帧与机器人动作；released sampler 已对语言指令做 CFG | 正文未说明 | 未描述 |
| Cosmos3-Edge | WAM | 单个 DiT 同时生成未来视频帧与动作（表 6） | 正文未说明 | 未描述 |
| MolmoAct2 | VLA | transformer flow-matching action expert，条件于预训练 VLM 表示 | 正文未说明 | 未描述 |
| Qwen-GR00T | VLM+DiT | StarVLA 模块化：Qwen VLM + 独立 DiT action expert；论文括号标注“no pre-training” | 正文未说明 | 未描述 |
| Anchor-Align | VLA（微调方法） | 提供更丰富 VLM 特征的 VLA 微调方法，可耦合任意 base VLA（例如 Qwen-GR00T） | 正文未说明 | 未描述 |

> 论文没有描述上述模型的显式记忆模块，也没有历史帧采样窗口；ContrastFlow 的输入是当前观测 o=(I,L,q)。真实机器人缓存“上一 replanning step 的 attention mask”只是 mask 复用，不是记忆机制。

### 1.2 关键机制 (Key Mechanism)

- **观察**：在物体换位等分布移位下，base policy 的动作仍指向训练位置；但 text-to-vision attention 已从“要抓的物体”移到“新位置的目标”。attention 定位与动作条件化脱节。
- **负参考自生成**：不训练 unconditional branch，而是把策略自己最关注的视觉 token 置零，得到 I_-；同一噪声 chunk、同一 τ 下再预测一次速度 v_-。
- **速度场引导**：对比发生在 flow 速度场，而非动作分布重加权；v_CF = v + ω(v - v_-)。这使动作更强地依赖被 mask 的视觉证据。
- **attention sink 处理**：先用每个相机的小集合识别跨任务/层位置固定的 sink 并丢弃；再在 α 中检测空间孤立的亮斑，用邻居均值替换。论文称该过程自动、无需模型特定校准。
- **刷新与缓存**：仿真中每个 replanning step 重新计算 M；真实机器人用上一 replanning step 的 attention，并把原/掩码预测放进一个 batched pass 以降低延迟。
- **与 CFG 的关系**：CFG 需要训练时随机丢条件以得到 unconditional branch；Cosmos3 的 released sampler 已对语言做 CFG，ContrastFlow 保留指令、只遮视觉，两者在 RoboLab 上互补。

⚡ **Eureka Moment**：策略的 attention 已经知道该看哪里，动作却没跟上；把“mask 掉这些区域后的速度”当作负参考，就能在测试时把动作拉回视觉证据。

### 1.3 信息流/架构图 (Flow / Diagram)

```
I, L ──► vision-language tower ──► C, α(text→vision)   [q 按模型作为额外 token 进入 vision-language tower 或 action expert]
                                      │
                      top-ρ mask + sink filter ──► I_-
                                      │
A^τ, τ ──► action expert v_θ ──► v   = v_θ(A^τ, τ, (I,L,q))
                    └──────────► v_- = v_θ(A^τ, τ, (I_-,L,q))
v_CF = v + ω·(v - v_-)
A^{τ+Δτ} = A^τ + Δτ·v_CF      （每个 replanning step 内 K 个 Euler 步）
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**

```
v_CF = v + ω·(v - v_-)
v = 策略看原观测的速度；v_- = 策略看“高 attention 视觉 token 被 mask”观测的速度
```

**目标**：测试时增强动作生成对当前观测中“指令所关注视觉区域”的条件化，不更新策略参数。先给 flow 积分，再给对比引导与 attention mask。

```text
A^{τ_k} = A^{τ_{k-1}} + Δτ·v_θ(A^{τ_{k-1}}, τ_{k-1}, o)
Δτ = 1/K,  τ_k = k/K,  k = 1..K
```

```text
v     = v_θ(A^τ, τ, (I, L, q))
v_-   = v_θ(A^τ, τ, (I_-, L, q))
G     = v - v_-
v_CF  = v + ω·G,   ω ≥ 0
```

```text
bar α_i = (1/(N_h·|L|)) · Σ_{h=1..N_h} Σ_{j∈L} α_{ℓ*,h,j,i}
M = F(bar α)
I_- = 将 M 排名 top-ρ 的视觉 token 输入 embedding 置零后的图像
```

| 符号 | 含义 | 口径提醒 |
|------|------|----------|
| I, L, q | 相机图像、语言指令、机器人状态 | 当前观测 |
| C | vision-language tower 输出的视觉/文本 token 隐状态 | 条件，不是记忆 |
| A^τ ∈ R^{H×d_a} | 噪声动作 chunk | H 是动作 horizon，不是历史帧数 |
| τ, K, Δτ | flow time、Euler 步数、flow 步长 | K 不是物理时间步 |
| v_θ | action expert 预测的速度 | 冻结 |
| α_{ℓ*,h,j,i} | 第 ℓ* 层第 h 头中，instruction token j 对视觉 token i 的 attention | 固定层 |
| M, F | 注意力分数矩阵与 sink filter | 按相机网格排列 |
| ρ, ω | mask 比例、引导强度 | 论文按模型/设置分别取值 |

**直觉**：mask 掉关键视觉 token 后，速度场失去这部分证据；v - v_- 就是“这些证据对速度的贡献”。把它按 ω 加回原速度，相当于在每一步 flow 积分中放大视觉证据的影响。与 CFG 不同，负参考不是训练出来的无条件分支，而是策略自身对“缺证据观测”的预测。

**时序口径（编者注）**：论文的 K 是每个 action chunk 内的 flow 积分步数（Δτ=1/K），H 是动作 chunk 的 horizon，二者都不是历史上下文或记忆窗口；论文没有描述历史帧采样。若另行把等间隔动作帧按 Δt 展开，H 个预测帧的首末跨度是 (H-1)·Δt；若从当前参考 t 预测 t+1 至 t+H，终点距当前参考是 H·Δt。这些物理时间口径与本文的 flow 步数不是同一量，不能把连续的 future chunk 当成记忆窗口。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> **假设性玩具例子**：以下不是论文实测，仅用低维数值验算 flow 积分与对比引导。设 H=1、d_a=2，动作 chunk 是一个二维向量；K=2，Δτ=0.5；A^0=(0,0)。为简化，假设两步中速度不变：v=(1.0, 0.2)，v_-=(0.5, 0.35)，ω=1。于是 G=(0.5, -0.15)，v_CF=(1.5, 0.05)。

**验算（K=2 个 Euler 步）**

```text
step 1, τ=0:
A^{0.5} = (0,0) + 0.5·(1.5, 0.05) = (0.75, 0.025)

step 2, τ=0.5:
A^1 = (0.75, 0.025) + 0.5·(1.5, 0.05) = (1.5, 0.05)
```

对照：base 终点 = (1.0, 0.2)；masked 分支终点 = (0.5, 0.35)。引导后第一维从 1.0 增至 1.5（更朝向目标方向），第二维偏差从 0.2 降至 0.05。这个验算只说明“对比速度场会放大 x、压缩 y”的方向性，真实速度随 τ 和 A^τ 变化。

**方差缩小的线性化验算（仍为假设）**：论文报告，在生成一半时，masked 估计对噪声偏差的响应比原估计强约 12%，且两者去均值后的最终 plan 估计中位余弦相似度为 0.94。把它们简化为共线标量：原速度对某噪声偏差响应 δ，masked 响应 1.12δ。则

```text
ΔG = δ - 1.12δ = -0.12δ
Δv_CF = δ + ω·(-0.12δ) = δ·(1 - 0.12ω)

ω=1 → 0.88δ（该方向扰动缩小 12%）
ω=2 → 0.76δ（缩小 24%）
```

这说明“方向几乎相同、强度不同”的两条速度相减，会部分抵消共享噪声；但论文整体方差约降 49% 是实测结果，不能由这个简化模型直接推出。

## 4. 工程视角 (Engineering View)

| 工程问题 | 论文给出的信息 | 工程含义 |
|----------|----------------|----------|
| 额外计算 | 同一 A^τ、τ 做两次速度预测；真实机器人 batched pass；自定义 Triton kernel 提取 attention，其余 forward 保持 FlashAttention | 成本主要是一次额外预测与视觉 token 处理；论文称延迟接近 base，但正文未给毫秒数 |
| 延迟对比 | 图 7 为 success–latency（log scale）；ContrastFlow 接近 base π0.5；TAG 更慢，PCD 慢数倍 | 相对 PCD/TAG 有明显工程优势；精确吞吐需按模型实测 |
| attention 可得性 | 需要 text-to-vision attention 与视觉 token embedding | 黑盒 API 或仅输出动作的系统难以直接落地；需模型内部可访问 |
| sink filter | 位置固定 sink 每相机用小集合识别一次；孤立亮斑用邻居均值替换 | 一次性校准，不是每任务训练；但论文未给集合大小、层 ℓ*、邻居定义 |
| 超参 | π0.5：RoboLab ω=1, ρ=15%；LIBERO-PRO ω=2, ρ=15%；真实 ω=1, ρ=10%。Cosmos3：RoboLab ω=1, ρ=30%；LIBERO-PRO ω=3, ρ=5% | 没有统一超参；部署需按模型/域校准，不能把某一设置写成通用值 |
| 刷新频率 | 仿真每个 replanning step 重算 M；真实机器人用上一 step 缓存 | 缓存降低延迟但引入一步滞后；论文未给 replanning Hz 或 H 数值 |
| 动作 chunk 口径 | A^τ ∈ R^{H×d_a}；K 是 flow 步数 | H 与 K 都不是历史记忆窗口；连续 chunk 的预测区间不能当历史上下文 |

**部署建议（条件性分析）**：先在目标策略上验证 attention 是否稳定落在任务相关物体；再在小规模任务上扫 ω 与 ρ（论文图 3 的鲁棒范围较宽，但 ρ 超过 35% 时 mask 过大，masked prediction 不再隔离证据）。若系统对延迟敏感，复用上一 replanning step 的 mask 并做 batched pass；若任务高速动态，需额外验证一步滞后是否可接受——论文未覆盖该场景。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与模型来源（分开写）

论文的预训练信息只到架构层：π0.5 的 VLM tower 由预训练 VLM 初始化（正文举例 PaliGemma），action expert 做 flow matching；MolmoAct2 条件于预训练 VLM 表示；Cosmos3/Cosmos3-Edge 用 DiT 联合建模未来视频与动作；Qwen-GR00T 是 Qwen VLM + 独立 DiT action expert，论文括号标注“no pre-training”；Anchor-Align 是 VLA 微调方法。**各模型权重、训练数据是否开放，正文未说明，不能推断。** ContrastFlow 本身不训练、不引入辅助模型。

### 5.2 仿真评测

| 基准/设置 | 任务与训练条件 | 评测单位 | 关键结果（论文表 1） |
|-----------|----------------|----------|----------------------|
| RoboLab-120 | 120 个 zero-shot 操作任务，平均 9 个物体、2 个子任务；策略用真实世界数据训练，不做仿真 co-training；π0.5-DROID zero-shot | 每任务 10 episodes，每方法 1,200 rollouts | π0.5 总体 27.1→33.7（+6.6）；simple 30.6→35.5，moderate 27.2→34.4，complex 13.5→25.3（+11.8）。Cosmos3 总体 36.8→40.8（+4.0） |
| LIBERO-PRO | 四个 position-swap suites：Spatial、Object、Goal、Long；交换两个或更多物体位置，指令与图像仍识别目标 | 同表 1 报告 | π0.5 总体 26.9→33.1（+6.2）；Object 17.8→24.0，Long 5.2→11.8。Cosmos3 总体 19.1→23.9（+4.8）；Object 12.4→23.4（论文称接近翻倍，实际约 1.89 倍） |

**基线对比（π0.5，表 1）**：RoboLab-120 总体为 base 27.1、ACG 24.2、CAG 31.7、TAG 26.3（需额外训练）、PCD 28.3、ContrastFlow 33.7；LIBERO-PRO 总体为 base 26.9、ACG 27.3、CAG 23.0、TAG 28.3、PCD 28.4、ContrastFlow 33.1。Cosmos3 在表 1 只有 base 与 ContrastFlow 两行，不能把 π0.5 的基线结果移给 Cosmos3。Cosmos3 的 released sampler 已含语言 CFG，加入 ContrastFlow 后 RoboLab 从 36.8 到 40.8，作者据此主张二者互补。

**超参研究**：π0.5 在 LIBERO-PRO 的 22 个任务上（排除 base 近零成功的任务），跨四个 suite，每任务 50 trials；ω 从 0.5 到 6、ρ 从 5% 到 35%（每相机，ω=1 与 2 两条曲线）。论文报告在所示范围内均优于 base，且有较宽鲁棒区间；具体曲线数值未在正文给出。

**mask 选择与机制证据**：固定 ρ=15% 时，LIBERO-PRO 总体 success 为 base 26.9、lowest-attention 25.0、random 27.4、ContrastFlow 33.1（表 3）。RoboLab-120 的 attention mass 分析（表 2）显示：approach 阶段“要抓的物体”相对 no-task caption 为 1.27×（base）/1.30×（CF），transport 阶段“目的地”均为 1.41×；两种策略 attention 模式相近，但 CF 成功率高 6.6 个百分点。偏差/方差分析（图 4、表 4）：相对 base，CF 将 gripper 终点方差降约 49%、平方偏差降约 9%（120 个任务上几何平均）；固定每任务一个初始状态、每策略 32 个噪声初始化时，π0.5 success 25.6→31.0。表 4 的 plan center/spread 交换实验为：π0.5 27.1、Shifted π0.5（center 取 CF、spread 取 π0.5）30.8、Shifted CF（center 取 π0.5、spread 取 CF）30.0、CF 33.7，作者据此主张偏差与方差都贡献增益。

### 5.3 真实机器人设置

平台为 7-DoF UFactory xArm7；四个需要精细闭环对齐的任务：Cable Insertion、Adapter Relocation、Centrifuge Loading、Titration。真实机器人统一 ω=1、ρ=10%，mask 来自上一 replanning step，原/掩码预测 batched；无 force/tactile 反馈。

| 任务（trials/method） | Base | PCD | TAG | ContrastFlow |
|-----------------------|------|-----|-----|--------------|
| Cable Insertion（80） | 25.0 ± 4.8 | 63.8 ± 5.4 | 40.0 ± 5.5 | **75.0 ± 4.8** |
| Adapter Relocation（40） | 20.0 ± 6.3 | 32.5 ± 7.4 | 27.5 ± 7.1 | **62.5 ± 7.7** |
| Centrifuge Loading（40） | 25.0 ± 6.8 | 22.5 ± 6.6 | 30.0 ± 7.2 | **60.0 ± 7.7** |
| Titration（60） | 11.7 ± 4.1 | 30.0 ± 5.9 | 15.0 ± 4.6 | **50.0 ± 6.5** |

数值为 overall success（%），± 为 binomial standard error（论文表 5）。任务细节：Cable 的 cable 仅比 channel 窄 3 mm，7 种摆法（5 个示范位姿 + 2 个 OOD Target shift），CF 在 target shift 从 0% 到 70%；Adapter 三种 transfer 都示范过，主要考精度；Centrifuge 有 5 个转子朝向，OOD 中间槽从 5% 到 55%，示范槽 45%→65%；Titration 的 stopcock 约 12 mm 宽，6 种摆法，成功试验的停止液面 MSE 从 3.0 降到 2.5 mL²。

| 额外模型（架构，表 6） | Cable：base→CF | Adapter：base→CF |
|------------------------|----------------|------------------|
| Qwen-GR00T（VLM+DiT） | 17.1±6.4 → 40.0±8.3 | 0.0±0.0 → 43.3±9.0 |
| Cosmos3-Edge（WAM） | 34.3±8.0 → 54.3±8.4 | 20.0±7.3 → 50.0±9.1 |
| Anchor-Align（VLA） | 40.0±8.3 → 68.6±7.8 | 33.3±8.6 → 56.7±9.0 |
| MolmoAct2（VLA） | 60.0±8.3 → 88.6±5.4 | 40.0±8.9 → 63.3±8.8 |

论文称四个额外策略、两个任务上提升 20–43 个百分点；表 6 未给每任务 trials 数，正文也未给延迟毫秒数，均标注待补。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么**：在位置交换等分布移位下纠正“动作跟随训练先验”的偏差（仿真 LIBERO-PRO、RoboLab-120）；在真实机器人上改善精细对齐（四个任务 overall 均大幅高于 base）；跨架构迁移到 π0.5、Cosmos3、Cosmos3-Edge、MolmoAct2、Qwen-GR00T、Anchor-Align；相对 PCD/TAG 延迟更低；通过 mask attention 区域同时降低 plan 的偏差与方差。

**不能做什么/风险**：没有 attention 访问权限的模型无法用；attention 若未落在任务相关区域，mask 会选错证据；ρ 过大（论文在 35% 停止）会破坏负参考语义；ω 过大可能放大噪声，论文未给失效阈值，只给鲁棒范围；真实机器人只验证单臂、视觉伺服、无 force/tactile，未覆盖高速动态、移动/双臂/人形；真实样本量 40–80 trials/method，表 6 更小且未报告 trials；附录细节（ℓ* 具体层、sink 小集合大小、H、K、replanning 频率、延迟数值）在本次 HTML 正文中未提供，复现有缺口。

### 6.1 隐含假设 (Hidden Assumptions)

- **attention 可信**：分布移位下 text-to-vision attention 仍定位到正确物体/目标；论文表 2 与图 6 支持部分场景，但不是所有任务/模型的保证。
- **mask 语义有效**：置零高 attention token 近似“移除关键证据”，而非制造分布外输入；ρ 需受控。
- **可访问内部**：能读取固定层 attention 与视觉 token embedding，且能接受额外一次预测。
- **准静态假设**：真实机器人用上一 replanning step 的 attention 缓存；任务变化慢时成立，高速动态未验证。
- **固定层可迁移**：ℓ* 与 sink filter 跨任务/模型有效；论文未做层选择消融（正文未给）。
- **数据/权重开放未说明**：复现与跨平台部署需额外确认，不能假定所有模型权重公开。

## 7. 与相关工作对比 (Comparison)

| 方法 | 核心做法 | 训练/辅助需求 | π0.5 RoboLab-120 | π0.5 LIBERO-PRO | 真实 Cable / Adapter |
|------|----------|---------------|------------------|-----------------|----------------------|
| Base π0.5 | 冻结策略 | 无 | 27.1 | 26.9 | 25.0 / 20.0 |
| ACG | 扰动 temporal attention，改善 action chunk 一致性 | 推理时 | 24.2 | 27.3 | 正文未报告 |
| CAG | 对比语言条件/无条件预测，增强指令条件化 | 推理时 | 31.7 | 23.0 | 正文未报告 |
| TAG | target-erased 训练图像 + 固定背景/黑图参考 | 需额外训练 | 26.3 | 28.3 | 40.0 / 27.5 |
| PCD | 第一帧选物体 mask，跟踪+inpaint，重加权动作输出 | 需 prompt/检测器与跟踪 | 28.3 | 28.4 | 63.8 / 32.5 |
| **ContrastFlow** | mask 高 attention 视觉 token，放大速度场对比 | 无额外训练/辅助模型 | **33.7** | **33.1** | **75.0 / 62.5** |

与 CFG 的差别：CFG 对比的是“有/无语言条件”的训练分支；ContrastFlow 保留语言，只遮当前指令关注的视觉 token，且负参考来自冻结策略自身。与 PCD/TAG 的差别：不依赖外部检测器或 target-erased 训练图，mask 每个 replanning step 由策略自己的 attention 刷新。

**面试 Tip**：被问到时一句话答：“它把 CFG 的思想搬到 flow 动作速度场，但负样本不是训练出来的 unconditional branch，而是用策略自己的 text-to-vision attention mask 掉关键视觉 token；核心证据是 attention 已经定位目标而动作条件化不足，所以测试时放大 v-v_- 就能纠正行为先验。”

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 VLA 测试时适配/推理端引导的研究者；部署 flow-based action expert 且能访问 attention 的工程师；研究 OOD、行为先验和视觉 grounding 的分析者。
- **建议章节路径**：先读摘要 + 图 1/图 2（理解“attention 已定位、动作没跟上”）→ §3.1–3.3（flow 积分、对比速度、attention mask 与 sink filter）→ 表 1/表 5/表 6（仿真与真实机器人证据）→ §4.3–4.5（超参、mask 选择、偏差/方差机制）→ 需要时再看 §2 相关工作。
- **不值得精读的理由**：不做机器人学习或只关心训练新模型的人，读摘要即可；如果部署环境无法提取 attention，或任务要求高速动态/力控且不能接受一步缓存滞后，这篇的工程价值会明显下降。

---

**关键引用**：[论文](https://arxiv.org/abs/2612.27445) · [HTML 全文](https://arxiv.org/html/2612.27445)

[← Back to Theory](./README.md)