# ReCo：把技能印迹再激活并巩固进持续 VLA 学习 (ReCo: Reactivating and Consolidating Skill Engrams for Continual Vision-Language-Action Learning)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-21
>
> **论文**: ReCo: Reactivating and Consolidating Skill Engrams for Continual Vision-Language-Action Learning
> **链接**: https://arxiv.org/abs/2612.30528
> **核心定位**: 在无原始历史数据、每任务只保留一个标准 adapter 的持续 VLA 学习设定中，ReCo 不把旧 adapter 当成不可拆模块，而是在隐藏单元级别跨冻结 adapter bank 再激活稀疏单元，并把它们巩固进一个标准宽度 adapter，以同时减少遗忘和提升新技能学习。

> 版本说明：本笔记依据 arXiv:2612.30528v1（18 Dec 2026）的 HTML 正文（[正文链接](https://arxiv.org/html/2612.30528)）。本次未提供独立 PDF；来源记录中的候选摘要片段在 “mixing the fixed outputs o” 处截断，而正文摘要更完整，包含 “mean AUC 84.5 versus at most 71.4” 等结果。以下只以正文为证据，不用截断摘要补写正文主张。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 作者报告：在 LIBERO 三个 suite 上，ReCo 取得最高 AUC 且 mean NBT 为 -0.1；Mean AUC 84.5，高于 CLARE 的 82.3，也高于 replay 参考组最高 71.4（论文 Table 1） |
| 适合精读 | 如果你在做持续 VLA、adapter bank、无原始数据回放、技能复用或免遗忘训练，重点看 §3.2 SER、§3.3 FAC 和 §4.2 |
| 可以跳过 | 如果你只关心真实机器人部署或移动/双臂/人形泛化，这篇目前只有 LIBERO 仿真实验 |
| 落地可行性 | 中：推理只部署一个 3.16M 参数 adapter，但训练流程包含轨迹划分、跨 bank 选单元、折叠、refine 与条件蒸馏，复现复杂度高 |
| 主要风险 | 只在 LIBERO 仿真验证；每任务约 50 条示范，不是极少量；多数基线结果取自 CLARE 论文；adapter bank 与候选池随任务数增长 |

💡 **X-Ray 开场**：持续 VLA 的常见做法是把每个技能冻在一个 adapter 里，但新 adapter 要么从零训练，要么只混合旧模块的固定输出，旧知识没有被“拆开再用”。ReCo 的核心发现是：旧知识可以按隐藏单元再激活，让不同旧 adapter 的少量单元与新单元竞争固定预算，再折进一个标准 adapter。对 VLA 研究者来说，这意味着“记忆”不必只存在整块模块或回放数据里，也可以存在于可重组的单元级参数中。

📍 **研究全景时间线**

```text
2023  LIBERO 提出持续机器人操作基准（论文引用 [19]）
  → 2026  CLARE 提出冻结 adapter bank、自主 adapter routing 与扩展（论文引用 [32]）
  → 2026-12  ReCo 在 CLARE 基础上加入单元级 SER + FAC（arXiv:2612.30528v1）
  ← 当前位置：仿真 LIBERO 验证，真实机器人尚未评测
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入 | 输出 | 训练/推理差异 | 频率/时序 |
|------|------|------|----------------|-----------|
| 冻结 VLA policy | 相机观测、机器人状态、语言指令编码成的条件 c | flow-matching velocity field | 预训练后冻结 | 推理时每步调用 |
| 标准 adapter A_k | 条件 c | 残差 A_k(c) = U_k h_k(c) + u_k | 每任务学习一个宽 H 的 adapter | 推理只激活一个 |
| SER 展开模型 A_k^exp | 旧 bank 单元 + H 个新单元，经尺度校准 φ_k | 带门控 g 和读出新 readout R_k 的展开输出 | 只在训练阶段存在 | 16K iterations；每第 4 次迭代做一次 gate step |
| FAC 折叠模型 A_k^fold | TopH(g) 选出的 H 个单元 | 标准宽度 adapter | SER 折叠后得到的中间模型，不直接进入 bank；FAC 总是先将其在 D_k^fit 上 refine 为 A_k^ref，若 κ_k>1.15 再蒸馏出 A_k^dist，最终仅 A_k^ref 或通过替换测试的 A_k^dist 作为 A_k 冻结入 bank | 折叠后测 folding gap |
| FAC refine / distill | A_k^fold 或新单元初始化 | A_k^ref 或 A_k^dist | refine 总是做 4K updates；触发后 distill 再做 4K updates | 替换测试用 8 个 probe batches |
| CLARE router | 当前输入特征 | 激活一个 adapter | 推理时用 autoencoder discriminator 的最低重构误差选 adapter | 无 oracle task ID |

关键点：论文中 ReCo、CLARE 都使用 CLARE 的 DiT decoder、DINOv2 与 CLIP 条件特征、H=1024 的 adapter；ReCo 与 CLARE 的 deployed adapter 都是 3.16M 参数。SeqFFT、SeqLoRA、PackNet 及 replay 方法属于不同制度，不能把它们与 ReCo 的“冻结 bank + 单元级复用”混为同一种记忆机制。

### 1.2 关键机制 (Key Mechanism)

- **单元池而不是模块池**：每个旧 adapter 的每个隐藏单元都成为候选；候选激活先按 RMS 尺度对齐，再与 H 个新单元组成大小为 P_k=(k+1)H 的池。
- **固定预算竞争**：门控 g 满足 Σ g_i = H。提高某个单元的门控会降低其他单元，使跨 adapter 的单元真正竞争，而不是只选择一个旧 adapter。
- **held-out 打分**：readout、bias 和新单元在 D_k^fit 上拟合；门控 logits 只在轨迹级划分出的 D_k^rec 上学习，避免只拟合训练轨迹。
- **精确折叠**：按 TopH(g) 取 H 个最大门控单元，把门控和尺度吸收到输出权重 U_k。被丢弃单元仍留有一个小的 remainder ρ_k，所以折叠后的模型不等于展开模型。
- **Fidelity-Aware Consolidation**：先测折叠造成的 held-out flow-matching loss 比值 κ_k；总是 refine 折叠模型，κ_k>1.15 时再蒸馏展开模型；最后还要通过 ℓ_dist < 0.98·ℓ_ref 的替换测试才部署蒸馏模型。

⚡ **Eureka Moment**：旧技能不是“整块 adapter”，而是可拆成隐藏单元；让所有旧单元与新单元在固定预算下竞争，再用新 readout 重新赋义，最后折进一个标准宽度 adapter。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
D_k（当前任务示范）
  ├─ 按轨迹划分为 D_k^fit / D_k^rec
  ↓
冻结 bank B_{k-1} 的旧隐藏单元 + H 个新单元
  ↓
尺度对齐：φ_k = [h_0; ...; h_{k-1}; h_k] ⊘ s
  ↓
SER：
  - fit step：更新新生成器、R_k、b_k
  - gate step：只在 D_k^rec 上更新 logits α，保持 Σg=H
  ↓
TopH(g) 选出 S_k，精确折叠为 A_k^fold（宽 H）
  ↓
FAC：
  测 κ_k = L_FM(A_k^fold; D_k^rec) / L_FM(A_k^exp; D_k^rec)
  ├─ 总是 refine：A_k^fold → A_k^ref
  └─ 若 κ_k > 1.15：用 A_k^exp 作 teacher 蒸馏 A_k^dist
  ↓
替换测试：ℓ_dist < 0.98·ℓ_ref ? 选 A_k^dist : A_k^ref
  ↓
A_k 冻结入 bank；推理只用一个 adapter + CLARE 路由器
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```text
固定 H 个隐藏单元，让旧 bank 与新单元竞争门控；折入一个标准 adapter，并用折叠损失比决定是否进一步蒸馏。
```

**目标**：从 P_k 个候选中选 H 个单元，使展开模型在新任务上拟合，同时让折叠后的标准 adapter 仍保真。论文的稀疏选择目标是：

```text
min_g  L_FM(g ⊙ φ_k)
s.t.   g ∈ {0,1}^{P_k},  1^T g = H
```

这是组合问题。作者用 capped simplex 的熵平滑松弛得到可微门控：

```text
g_i = sigmoid((α_i + η) / τ)
Σ_i g_i = H
```

其中 η 是共享乘子，用可微 Newton 步骤求预算约束；τ 是温度。作者 Proposition 1 声称：该式是 “α^T g + τ Σ_i H(g_i)” 在 Δ_{P_k,H} 上的唯一最大化子，且 TopH(g)=TopH(α)；τ→0 时趋近精确子集选择。τ 始终为正，所以被丢弃单元仍保留小门控，这正是折叠后需要检查保真度的原因。

展开模型与折叠：

```text
A_k^exp(c) = R_k (g ⊙ φ_k(c)) + b_k

S_k = TopH(g)

D_k ← D_pool[S_k, :],  d_k ← d_pool[S_k],  u_k ← b_k
U_k ← R_k[:, S_k] diag(g_{S_k} ⊘ s_{S_k})

A_k^fold(c) = A_k^exp(c) - ρ_k(c)
ρ_k(c) = Σ_{i∉S_k} g_i φ_i(c) r_i
```

折叠后测：

```text
κ_k = L_FM(A_k^fold; D_k^rec) / L_FM(A_k^exp; D_k^rec)
```

作者 Proposition 2 在局部线性化、readout 对无正则 flow-matching loss 平稳的假设下给出：

```text
L_FM(A_k^fold) ≈ L_FM(A_k^exp) + E[ || J ρ_k ||_2^2 ]
```

因此 κ_k−1 被解释为丢弃 remainder 带来的相对损失近似；折叠点的梯度指向需要被保留下来的单元重建被丢函数。注意这是作者在局部假设下的理论分析，不是闭环任务成功率的直接度量。

| 符号 | 含义 |
|------|------|
| c | 相机观测、机器人状态、语言指令融合后的条件 |
| H | adapter 宽度，也是 SER 的固定单元预算；实验 H=1024 |
| P_k | 候选池大小，论文公式为 (k+1)H |
| g_i | 第 i 个候选单元的任务级门控，不是逐样本路由 |
| α_i | 门控 logit；TopH(g)=TopH(α) |
| η, τ | 预算乘子与温度 |
| s_i | 旧/新单元在 D_k 上估计的 RMS 尺度 |
| R_k | 展开模型的新 readout |
| κ_k | 折叠前后 held-out flow-matching loss 比值 |
| δ_trig, δ_keep | 蒸馏触发阈值 1.15 与替换阈值 0.98 |

**直觉**：不是问“旧 adapter 要不要用”，而是问“旧 adapter 里哪些单元值得进入新任务的 H 个槽位”。固定预算让单元竞争；新 readout 让旧单元为新任务重新解释；折叠损失比让系统知道这一步丢了什么。

## 3. 带数字走一遍：玩具例子 (Worked Example)

以下数值是**假设玩具例子**，不是论文实验；用于验算折叠恒等式和 remainder 的含义。

假设 H=2，P=4，某任务得到：

```text
φ = [1.0, 0.5, 0.2, 0.1]
r = [2.0, 1.0, 3.0, 4.0]
g = [0.8, 0.7, 0.3, 0.2]   且 Σg=2.0
```

门控最大的两个单元是 1、2，因此 S={1,2}。展开模型：

```text
A_exp = 0.8×1.0×2.0 + 0.7×0.5×1.0 + 0.3×0.2×3.0 + 0.2×0.1×4.0
      = 1.6 + 0.35 + 0.18 + 0.08
      = 2.21
```

折叠只保留 S：

```text
A_fold = 0.8×1.0×2.0 + 0.7×0.5×1.0
       = 1.6 + 0.35
       = 1.95
```

remainder：

```text
ρ = 0.18 + 0.08 = 0.26
A_fold = A_exp - ρ = 2.21 - 0.26 = 1.95
```

验算成立：折叠对选中单元是精确的，误差全部来自未选单元的 ρ。若此时 held-out loss 比值 κ 较大，说明丢弃的 ρ 对新任务不可忽略；FAC 的 refine 需要用保留单元重建这部分函数，或在 κ>1.15 时蒸馏完整展开模型。这个例子也说明：τ>0 时 g 不是 0/1，折叠后存在小 remainder 是结构性的，不是实现误差。

## 4. 工程视角 (Engineering View)

- **部署成本低**：推理阶段丢弃 expanded model、gates、readout、scales 和 teacher；bank 只存每任务一个标准 adapter，部署成本等于一个宽 H=1024、3.16M 参数的 adapter。Router 仍使用 CLARE 的 autoencoder discriminator，不需要 oracle task ID。
- **训练成本与任务数相关**：候选池 P_k=(k+1)H 随任务数线性增长，SER 要在更大的池上做交替 fit/gate step。论文报告 SER 16K iterations，其中每第 4 次迭代做一次 gate step，使用 10 条 held-out 轨迹；FAC refine 4K updates；触发蒸馏时再 4K updates。不能把这些“iterations/updates”误写成 rollout 次数。
- **存储边界**：ReCo 不存历史原始示范，但保留冻结 adapter bank；adapter 参数本身仍可能编码任务信息。论文说 no stored data 指的是不回放旧演示，不等于不增长参数存储。bank 随任务数线性增长，推理激活成本不增长。
- **训练-推理不一致点**：SER 的展开模型与折叠模型在训练中同时存在；最终只部署一个标准 adapter。蒸馏触发和部署选择是两件事，蒸馏可以训练但不部署。
- **时序边界**：本文没有历史观测帧窗口或未来预测帧 horizon 的统一设置；flow matching 的动作 chunk 是预测目标，不是记忆窗口。若工程上额外引入均匀采样历史帧，K 帧首末跨度为 (K−1)×Δt；若从当前参考预测 t+1 至 t+H，终点距当前参考为 H×Δt。这是条件性说明，不是论文设置；不能把动作 chunk 长度写成所有实验共有的记忆窗口。
- **工程风险**：折叠与蒸馏依赖 held-out 轨迹、probe batches 和阈值；替换测试是离线 loss 选择，不是闭环成功率选择。论文也明确没有用闭环成功来选模型。

## 5. 数据与评测 (Data & Eval)

### 预训练

论文使用 CLARE 的 DiT decoder，条件来自 DINOv2 与 CLIP 特征；policy 先在 LIBERO-90 上预训练，然后在三个 LIBERO suite 上做持续学习。adapter 作用于 condition projection，实验 H=1024，d_c=2576，d_z=512；每个 deployed adapter 3.16M 参数。以上是论文报告的设定，不是本文推测。

### 持续学习与仿真评测

- 三个 suite：LIBERO-Long、LIBERO-Goal、LIBERO-Spatial；每个 suite 10 个任务，任务按序列到达，每任务约 50 条示范。注意：论文摘要/引言称 “few demonstrations per skill”，但实验节明确约 50 条/任务；工程复现应按实验节理解。
- 持续学习阶段 k 只使用当前任务 D_k；不存旧任务原始数据；旧任务仍需执行。
- 每个 stage j 后，对已学任务 T_0…T_j 各做 100 次 closed-loop rollouts，使用不同初始物体配置；没有 oracle task ID。
- AUC 和 NBT 定义（论文 Appendix B）：

```text
AUC = (1/N) Σ_i [ 1/(N-i) Σ_{j=i}^{N-1} r_{j,i} ]

NBT = (1/(N-1)) Σ_i [ 1/(N-1-i) Σ_{j=i+1}^{N-1} (r_{i,i} - r_{j,i}) ]
```

其中 r_{j,i} 是训练到 stage j 后任务 T_i 的成功率；N=10。NBT 正数表示遗忘，负数表示对早期任务有平均提升。论文报告的 ReCo Mean NBT 为 -0.1，不能简单说成“零遗忘”，而应说“按该定义接近零且略负”。

论文 Table 1 的主要结果：ReCo 在 Long/Goal/Spatial 的 AUC 为 73.5/91.3/88.7，Mean 84.5；CLARE 为 71.3/89.2/86.4，Mean 82.3；replay 参考组最高 Mean 为 ER 的 71.4。ReCo 的 NBT 为 -0.2/0.0/-0.1，Mean -0.1；CLARE 为 0.1/-0.1/0.5，Mean 0.2。Final SR（论文 Table S1）ReCo 为 73.5/91.5/88.9，Mean 84.6；CLARE 为 71.3/89.1/86.1，Mean 82.2。

### 真实机器人

论文没有真实机器人实验；结论中把“扩展到真实机器人技能流”列为未来方向。因此所有成功率数字都应理解为 LIBERO 仿真闭环 rollouts，不应外推到真实厨房、装配线或移动操作。

> 条件性备注：论文实验段写候选池 “从 2,048 增至 10,240”，但公式 P_k=(k+1)H 在首任务 k=0 时为 1024。正文未解释该表面差异，可能是从第二个任务计；复现时应按算法实际构造核对。这是本笔记对正文一致性的提醒，不是论文新增实验。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么**：

- 在不回放旧原始示范的设定下，利用冻结 adapter bank 中的旧单元帮助新任务。
- 保持 deployed model 不随任务数增长：推理仍是一个宽 H adapter。
- 在 LIBERO 三个 suite 上作者报告 AUC 高于 CLARE，mean NBT 接近零。
- 通过 κ_k 与替换测试，让“折叠保真”与“是否蒸馏”分阶段决策。

**不能做什么或证据不足**：

- 没有真实机器人验证；不能声称真实场景同样有效。
- 没有跨机器人形态、移动操作、双臂或人形实验。
- 没有证明 adapter bank 不泄露任务信息；no stored data 不等于无参数记忆。
- 没有证明在极少示范（如每技能 3–5 条）下仍成立；LIBERO 实际约 50 条/任务。
- 没有给出推理延迟、控制频率、吞吐的实测数字；只能从“一个 3.16M adapter”推断部署成本与 CLARE 同量级。
- 消融主要在 LIBERO-Long 上做，不能把 Long 的消融排序直接外推到 Goal/Spatial。

**关键消融告诉我们条件性结论**（均来自论文，LIBERO-Long）：

| 变体 | AUC | Final SR | 含义 |
|------|-----|----------|------|
| SER only（无 FAC） | 19.5 | 19.5 | 只选单元不巩固会严重退化 |
| FAC only（无旧单元） | 70.3 | 70.3 | 只巩固不复用仍低于 CLARE 71.3 |
| 整块 adapter 复用 | 62.3 | 62.6 | 模块级复用反而低于从零训练 |
| 无门控预算 | 49.6 | 49.3 | 固定预算竞争是关键 |
| 均匀门控随机子集 | 70.9 | 70.9 | 有池不等于会选 |
| 无 polarization | 72.9 | 72.3 | 门控极化有助折叠，但幅度较小 |
| 学习历史单元（ReCo） | 73.5 | 73.5 | 完整组合最好 |

### 6.1 隐含假设 (Hidden Assumptions)

- **轨迹级 split 足以代表泛化**：D_k^fit / D_k^rec 的划分被默认能区分“拟合”与“泛化”；如果示范轨迹高度同质，held-out 门控可能仍过拟合。
- **held-out flow-matching loss 可代理任务保真度**：κ_k 与替换测试都是离线 loss，不是闭环成功率；论文明确不用成功率为选择标准，但这也意味着离线 loss 与成功之间的相关性未被单独证明。
- **旧单元尺度校准足够**：用 D_k 上 RMS 尺度把不同 adapter 单元变得可比；如果新任务分布与旧任务差异大，RMS 归一化是否保持“检测内容”而非“响应强度”仍需验证。
- **冻结 bank 的单元可迁移**：SER 假设旧 adapter 的隐藏单元对新任务有可利用特征；随机 bank 对照 70.0 低于学习 bank 73.5，支持这一点，但只限于 LIBERO-Long。
- **路由可靠**：ReCo 与复现的 CLARE 都使用自主 router，无 oracle task ID；若 router 在相似任务间混淆，AUC/NBT 会受影响，论文没有单独报告路由错误率。
- **privacy 论点未量化**：作者把不存历史数据与隐私约束联系起来，但没有分析 adapter 参数的可逆性或隐私泄露。

## 7. 与相关工作对比 (Comparison)

| 方法 | 论文确认的架构/更新 | 数据与记忆 | 部署/适用场景 |
|------|--------------------|------------|---------------|
| **ReCo** | 冻结 VLA + 每任务标准 adapter；SER 跨 bank 选隐藏单元；FAC refine/条件蒸馏 | 不存历史原始示范；保留冻结 adapter bank；adapter 随任务数增长 | 只部署一个 3.16M adapter；LIBERO 仿真 |
| **CLARE** | 冻结 VLA + 每任务 adapter 从零训练；autoencoder discriminator 路由 | 无原始回放；保留 adapter bank | 一个 adapter 推理；ReCo 的主要对照 |
| **SeqFFT** | 顺序全量微调共享权重 | 不存历史数据；无模块化 bank | 共享权重更新，论文中遗忘严重 |
| **SeqLoRA** | LoRA 参数高效更新共享权重 | 不存历史数据；无模块化 bank | 同样受共享更新遗忘影响 |
| **PackNet** | 迭代剪枝做参数隔离 | 不存历史数据 | 参数隔离，但论文 Table 1 中 AUC 很低 |
| **ER** | 回放存储的示范 | 存过去示范 | replay 参考组，Mean AUC 71.4 |
| **LOTUS** | 论文将其列为 replay 参考 regime；Related Work 称其组合发现的技能 | 具体存储形态正文未细述 | 仅在部分 suite 有结果，表中多处为 “–” |
| **DMPEL** | Table 1 列为 replay 参考 regime；Related Work 称其为 mixing learner，组合低秩专家库固定输出 | 正文未在本节细述其存储数据形态；不把它与其他 replay 方法合并归属 | Goal 78.0，Mean 68.7 |
| **MLR** | 论文 Related Work 称其回放多模态 latent | 存 latent，不是原始示范 | 仅 Goal 有 77.2 结果 |

> 面试 Tip：被问到“ReCo 和 CLARE 最大区别”时，不要只说“多了两个模块”。要答：CLARE 仍从零训练每个新 adapter，旧 bank 只是被路由；ReCo 在隐藏单元级别跨 bank 竞争固定预算，并用 FAC 处理折叠后 remainder，因此它试图让旧 bank 成为新任务的学习基础，而不只是存储归档。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做持续 VLA / 持续模仿学习的博士生；需要设计无原始回放、模块化 adapter 记忆的算法工程师；研究参数隔离与单元级复用机制的人。
- **建议章节路径**：先读 §3.2 SER 的“预算门控 + held-out 打分 + 精确折叠”，再看 §3.3 FAC 的 κ_k 与替换测试，最后读 §4.3 消融理解为什么“整块复用反而更差”。如果只关心结果，可先看 Table 1、Table 2、Table 4。
- **不值得精读的理由**：如果你不做机器人学习，或已经熟悉 CLARE/AdapterFusion 这类模块化持续学习，读摘要和 Table 1 即可；若你关心真实机器人或每技能 3–5 条示范，这篇当前证据还不够。

---

**关键引用**：[论文摘要页](https://arxiv.org/abs/2612.30528)｜[论文 HTML 正文](https://arxiv.org/html/2612.30528)

[← Back to Theory](./README.md)