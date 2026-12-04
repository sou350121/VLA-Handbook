# 什么能力真正迁移到动作：VLM 能力与 VLA 性能的关联 (What Transfers to Action: Linking VLM Capabilities to VLA Performance)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-04
>
> **论文**：What Transfers to Action: Linking VLM Capabilities to VLA Performance
> **链接**: https://arxiv.org/abs/2612.05699
> **核心定位**：系统追问“更强的 VLM 是否带来更强的 VLA”，并用能力评测、相关分析与干预分析三条线，给出“部分迁移”的实证答案。

**来源说明**：本文依据 arXiv:2612.05699v1 的 HTML 全文（2026-12-03）撰写；本次未获得独立 PDF 版本。该 HTML 的摘要与元数据摘要一致，未发现需要以 PDF 正文覆盖摘要的差异。文中数字均取自该全文的表格与正文，未用候选摘要补写或替代论文主张。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 在 5 个 backbone、RoboTwin 50 任务设置下，匹配输入类型的 VQA 准确率与闭环成功率正相关；深层 projector 特征可把动作往反事实方向推；但相关分析只有 5 个点，机制证据是部分性的。 |
| 适合精读 | 如果你在做 VLA backbone 选型、具身能力评测设计或机制可解释性，重点看 §4.3、§4.4、§6.3、§7.2。 |
| 可以跳过 | 如果你只关心新 SOTA 模型或真实机器人部署，这篇距离中等：它主要是分析性研究，不是新策略架构。 |
| 落地可行性 | 中低。需要全量 fine-tune 5 个 backbone × 2 种输入设置 × 450,000 training updates；结论依赖 RoboTwin 单一仿真 suite。 |
| 主要风险 | 5 个 backbone 的相关分析统计功效弱；MVS 的 Pearson 与 Spearman 方向不一致；真实机器人未验证；MVS 同时增加图像数量，不能单独归因于时序能力。 |

💡 **X-Ray 开场**

这篇论文问三个问题：VLM 分数更高，VLA 一定更强吗？VLM 的能力在适配成动作策略后还在吗？如果还在，它以什么形式影响动作预测？答案不是简单的“是”。在作者设置的 5 个 backbone 和 RoboTwin 50 任务里，匹配输入类型的 VQA 分数与成功率正相关，深层 projector 的特征还能把动作往反事实方向推；但相关分析只有 5 个点、p 值不显著，通道预测的提升也有限。对 VLA 研究者意味着：选 backbone 时，应看“与策略输入匹配的能力分数”，而不是只看总榜；同时要警惕“能力分数高”被训练 recipe、动作头容量和数据量混杂。

📍 **研究全景时间线**

```
2022 RT-1 → 2023 RT-2 → 2024 π0 → 2025 RoboTwin 2.0
→ 2026 RoboVLMs / VLM4VLA → 2026 本文
```

仅列论文参考文献中有明确年份的节点；不表示完整谱系，也不把未确认年份的模型塞进时间线。

## 1. 核心架构/方法总览

### 1.1 系统对比概览

论文由两部分组成：**VLM-VLA-Bench** 负责测 VLM 的操控相关能力；**VLM-VLA-Analysis** 负责把能力分数与下游 VLA 行为连起来。下游策略不是一个新模型，而是把 5 个已评测的 VLM backbone 套进 StarVLA 的 PI-v3 架构（π0 的修改版），在 RoboTwin 50 任务上全量 fine-tune。

| 模块 | 输入 | 输出/时间语义 | 训练/推理 | 逐模型归属 |
|------|------|----------------|-----------|------------|
| VLM-VLA-Bench | 单帧、多视角、时序、多视角时序的机器人观测 + 多选题 | 离线 VQA 准确率；不是动作 | 12 个 VLM 直接评测，不训练 | 12 个 VLM 各自评测；不是所有模型都覆盖全部输入类型 |
| VLA 策略（MV） | 3 个同步相机视角 @ 当前时刻 | 当前观测；无历史帧 | 450,000 training updates；全量 fine-tune | 5 个 backbone 各训一个 MV 策略 |
| VLA 策略（MVS） | 3 视角 × 3 个时间点 = 9 张图；时间点 [-30,-15,0] @30fps，即 [-1.0,-0.5,0] 秒 | 6 张历史图 + 3 张当前图；历史跨度 1.0 秒，历史帧数 2 | 同上 | 5 个 backbone 各训一个 MVS 策略 |
| Action-DiT / action head | 逐层 VLM 特征 + 动作 token | 输出 50 × 14 的绝对关节位置 chunk；这是未来预测区间，不是历史上下文 | 训练时 target chunk 重复 8 次做 flow-matching 噪声/时间采样；推理 4 步积分 | action-model depth 逐模型等于其语言模型深度；共享宽度 1,024、16 个 64 维 head |
| 仿真评测 | RoboTwin full suite，50 任务 | 每个任务 100 episodes；报告每任务成功率与 50 任务均值 | 最终 checkpoint 在 450k updates 评测 | 10 个策略（5 backbone × 2 输入设置）分别评测 |
| 数据开放 | 作者称 benchmark 数据与 5 个 VLA checkpoints 将发布 | 摘要称 available，§9 称 will be released | 本文未独立核验发布内容 | 不能把“将发布”理解成每个模型都已开源 |

**逐模型架构归属**（论文 Table 7；action-model depth 逐模型匹配，不是统一配置）：

| Backbone | 语言模型 depth | hidden size | 是否有 MV 策略 | 是否有 MVS 策略 |
|----------|----------------|-------------|----------------|-----------------|
| Qwen3.5-2B | 24 | 2,048 | 是 | 是 |
| Qwen3.5-4B | 32 | 2,560 | 是 | 是 |
| Qwen3.5-9B | 32 | 4,096 | 是 | 是 |
| Qwen3-VL-4B-Instruct | 36 | 2,560 | 是 | 是 |
| SmolVLM2-2.2B | 24 | 2,048 | 是 | 是 |

> 关键归属：共享的是 action-model 宽度 1,024、16 个 attention head（每头 64 维）、优化器与学习率等；**不共享的是 action-model depth**，它逐 backbone 等于语言模型深度（24/32/32/36/24）。因此不能说“5 个 backbone 用完全相同的动作头配置”。

### 1.2 关键机制

1. **能力评测不是完整正交设计。** Bench 有 4 类能力（空间理解、语义理解、规划、进度与失败）和 4 种输入设置（single-view、multi-view、sequential、multi-view sequential），但任务—输入矩阵是稀疏的：CVM/VT 只出现在 MV/MVS，NSP/LHP 没有 MV，LER 只在 SQ/MVS，TCP 没有 SQ/MVS。Table 6 明确说这些子集不必包含相同问题，不能把“加视角/加帧”的差异当成因果效应。因此更准确的说法是“按可用输入类型分别报告”，而不是“4×4 完全正交、可独立打分”。

2. **相关分析用 5 个 backbone 做配对。** 每个 backbone 训 MV 和 MVS 两个策略；把闭环成功率与匹配输入子集的 VQA 准确率做相关，同时用 single-view VQA 和全 Bench 分数做参照。统计量是 Pearson r、Spearman ρ，以及对 ρ 做 5 点置换得到的双侧 exact p 值。

3. **干预分析用事实—反事实对。** Q1 交换两个物体的水平位置，指令不变；Q2 交换指令中被操作物与参考物的角色，图像不变。每次只替换一个 projector 的输出，看动作 chunk 是否向 donor 条件移动。

4. **通道定位用线性探针。** 分别在 VLM 和 VLA 中找对同一反事实变化敏感的 MLP 通道；用 120 个训练对拟合 ridge 回归，在 8 个 held-out 对上预测 VLA 的 action-sensitive 通道位置，并与随机通道、训练频率基线比较 overlap。

5. **表征可分性作为补充视角。** 用最近质心分类测 VLM/VLA 表征对 10 个任务的分辨能力，比较适配前后；结果显示适配后语言表征全部下降，视觉表征 4/5 下降（Qwen3-VL-4B 例外上升 +4.90），说明适配会重组任务相关表征。

⚡ **Eureka Moment**：VLM 的能力不是以“总榜分数”整体搬家，而是以“匹配输入类型的可测能力”和“深层 projector 中的可定向特征”两条通道，**部分地**进入 VLA 的动作预测。

### 1.3 信息流/架构图

```
MV:  3 views @ t
MVS: 3 views × {t-1.0s, t-0.5s, t}   → 9 images = 6 history + 3 current
                ↓
        VLM backbone（逐层 hidden states）
                ↓
        layerwise projectors（论文干预覆盖 0..30 层）
                ↓
        Action-DiT（depth 逐模型 = LM depth）
          cross-attention to VLM features
          self-attention over action tokens
                ↓
        50 × 14 absolute joint-position chunk（未来预测）
                ↓
        4 步 flow 积分 → 机器人执行
```

> 时间语义必须先分清：MVS 的 3 个时间点是**已观测历史 + 当前**，其中只有 2 个历史帧；action chunk 的 50 步是**未来预测区间**。连续未来 chunk 不能直接当作历史上下文或记忆窗口；也不能把 50 步或 1.0 秒写成所有实验共有的记忆窗口——MV 设置根本没有历史帧。

## 2. 数学核心

📌 **Napkin Formula**（一行抓住本质）：

```
q_j = ⟨ã_r^(j) − a_r, a_d − a_r⟩ / ||a_d − a_r||²
```

q 是“替换第 j 个 projector 后，动作沿 donor 方向恢复了多少”的投影系数；q=0 表示没动，q=1 表示完全变成 donor 动作。

**目标**：先测 VLM 能力，再看能力分数是否与 VLA 成功率相关，最后用干预判断“能力相关特征”是否真的进入动作预测。

**公式 1：单 projector 干预的投影系数**

```
q_j = ⟨ã_r^(j) − a_r, a_d − a_r⟩ / ||a_d − a_r||²
```

**公式 2：通道方向敏感度**

```
s_(ℓj)^(r←d) = (1/|T|) · Σ_(t∈T) (h_(ℓtj)^d − h_(ℓtj)^r) · (∂f / ∂h_(ℓtj)^r)
```

**公式 3：从 VLM 通道预测 VLA 通道的 ridge 映射**

```
(Ŵ, b̂) = argmin_(W,b) Σ_(i=1..120) ||y_i − W x_i − b||² + λ||W||_F²
```

**公式 4：任务可分性（最近质心分类）**

```
ŷ_(i,d) = argmax_c ⟨x̃_(i,d), μ̂_(c,d)^(-i)⟩
S(d) = (1/n) · Σ_i I[ŷ_(i,d) = y_i]
```

**编辑补充的时序核算**（不是论文公式，用于防止混淆历史与未来）：

```
历史采样跨度 = (N_t − 1) × Δt
未来 chunk 终点距当前参考 = H × Δt_a
```

| 符号 | 含义 | 本文取值/备注 |
|------|------|----------------|
| r / d | recipient / donor 条件 | Q1 或 Q2 的一对样本 |
| C_k | 第 k 个 projector 的输出张量 | 干预时逐 projector 替换 |
| a_r / a_d | 未编辑的 recipient / donor 动作 chunk | 归一化动作空间 |
| ã_r^(j) | 替换第 j 个 projector 后的 recipient 预测 | 保持输入与推理噪声固定 |
| q_j | 动作差异沿 donor 方向恢复的比例 | q>0 表示向 donor 移动 |
| h | MLP 通道激活 | 层 ℓ、通道 j、token t |
| f | readout | VLM：donor 答案 logit − recipient 答案 logit；VLA：动作变化在 donor 方向的投影 |
| s | 通道方向敏感度 | 取一对样本中较弱方向 |
| S_Q / S_A | VQA-sensitive / action-sensitive 通道集合 | 在 discovery scene 选高分通道 |
| x_i / y_i | VLM / VLA 通道的二元向量 | 按层与通道索引 |
| W / b | ridge 映射参数 | 120 个训练对；8 个 held-out 对 |
| N_t | 采样时间点数（编辑补充符号） | MVS 为 3，含当前 |
| Δt | 相邻采样时间点间隔 | MVS 为 0.5 秒 |
| H | action horizon | 论文设置为 50 步 |
| Δt_a | 动作步长时间 | 论文未给秒数；玩具例子中假设 |

**直觉**：q 是几何投影，不是分类准确率；s 是“把通道激活从 recipient 换成 donor 时，readout 会怎么变”的一阶方向导数；ridge 是线性探针，只能说明“位置可部分预测”，不能说明因果；separability 是表征层面对任务标签的线性可分性，适配后下降不矛盾——它说明表征被动作训练重组了。

## 3. 带数字走一遍：玩具例子

> 以下两个例子均为**假设**，仅用于演示计算，不是论文实验设置。

**例 1：q 的投影计算**

假设 recipient 动作 `a_r = (0, 0)`，donor 动作 `a_d = (2, 0)`，替换某个 projector 后得到 `ã_r = (0.5, 0)`。则：

```
q = ⟨(0.5,0) − (0,0), (2,0) − (0,0)⟩ / ||(2,0) − (0,0)||²
  = (0.5×2 + 0×0) / (2² + 0²)
  = 1 / 4
  = 0.25
```

验算：动作差是 `(2,0)`，干预后移动了 `(0.5,0)`，正好是 donor 方向的 25%。这接近论文 Table 4 中 layer 28 的 Q1 均值 0.2369、Q2 均值 0.2383 的量级——也就是说，即使最强层，也只恢复了约四分之一的反事实动作差异，不是“完全控制”。

**例 2：历史跨度与未来 chunk 的区分**

假设 MVS 采样 3 个时间点，相邻间隔 `Δt = 0.5 s`：

```
历史采样跨度 = (N_t − 1) × Δt = (3 − 1) × 0.5 = 1.0 s
历史帧数 = N_t − 1 = 2
```

验算：3 个时间点含当前，历史只有前两个，跨度 1.0 秒；这与论文 `[-30,-15,0] @30fps` 对应的 `[-1.0,-0.5,0]` 秒一致。

再假设 action horizon `H = 50`，动作步长 `Δt_a = 0.1 s`（**这是假设，论文没有给 Δt_a**）：

```
未来 chunk 终点 = H × Δt_a = 50 × 0.1 = 5.0 s
```

验算：50 × 0.1 = 5.0。这个 5.0 秒是“假设的未来区间”，不能写成论文的记忆窗口；论文只给 horizon 50 步，没有把它换算成秒。历史 1.0 秒和未来 5.0 秒是两件事，不能相加成“6 秒记忆”。

## 4. 工程视角

| 维度 | 论文设置 | 工程含义 |
|------|----------|----------|
| 训练更新 | 450,000 training updates / seed 42 | 不是 450k epochs；是全量 fine-tune 的更新步数 |
| 训练范围 | backbone、projectors、action model 全部联合优化，无冻结模块 | 成本高；不是轻量 adapter |
| Batch | effective global batch 64 | 大 batch 训练；显存与吞吐要求高 |
| 动作表示 | 50 × 14 绝对关节位置 chunk；训练目标归一化 | 执行时需处理 chunk 内时序；chunk 是未来，不是历史 |
| Flow 训练/推理 | 训练重复 8 次；推理 4 步积分 | 推理延迟与 4 步积分相关；论文未给硬件延迟 |
| 输入规模 | MV 3 图；MVS 9 图（6 历史 + 3 当前） | MVS 的视觉 token 约为 MV 的 3 倍；推理成本更高 |
| 评测 | 50 任务 × 100 episodes = 5,000 episodes/checkpoint；10 个策略 → 50,000 episodes | 评测预算大；论文未报告总 GPU 小时 |
| 训练预算敏感性 | 2B 与 4B 的成功率差距在 150k/300k/450k 分别为 8.38/3.34/1.74 pp | 训练预算会缩小 2B 与 4B 的差距（8.38/3.34/1.74 pp）；源文未显示其改变排序，不能只看最终点 |
| 动作头容量 | 4B 的 action head 从 1,024 加宽到 1,536，MV 成功率 79.40% → 82.32% | 更大 backbone 的收益部分依赖动作头容量 |
| 数据量 | Qwen3.5-2B 训练演示从 550/任务降到 275/任务，MV 81.14% → 77.44% | 数据量也会改变排序；不能把差异全归给 backbone |

**条件性分析**：MVS 比 MV 高，不能直接解释成“时序能力被利用”。MVS 同时把图像数从 3 增加到 9，视觉 token 与 cross-attention 成本都上升；论文没有做“同样 9 图但打乱时间顺序”或“3 图 + 历史但减少视角”的控制。因此 MVS 的增益至少混合了“更多视觉证据”和“历史信息”两个因素。

**部署约束**：策略输入不含本体感觉（proprioceptive state），只靠视觉与语言；执行 50 步绝对关节 chunk 时，底层控制器仍需处理插值、时序与安全检查。MVS 的历史窗口只有 1.0 秒，不是长记忆；不能把 action chunk 的 50 步当成记忆窗口。

## 5. 数据与评测

### 5.1 预训练与 VLM 离线评测

论文不预训练 VLM，也不为 Bench 训练 VLM，只评测 12 个已预训练模型；但其中 5 个会作为 VLA backbone 被全量 fine-tune（backbone、projectors、action model 均无冻结模块，Table 8）。Bench 共 11,376 道多选题，来自 AgiBotWorld、DROID、RoboTwin 2.0、ViFailback 四个数据源，覆盖真实与仿真操控观测。输入设置分布：

| 输入设置 | 题数 |
|----------|------|
| single-view | 2,639 |
| multi-view | 3,335 |
| sequential | 1,658 |
| multi-view sequential | 3,744 |
| 合计 | 11,376 |

10 个任务分属 4 类能力：空间理解（RDP、RPL、CVM、VT）、语义理解（TCP）、规划（TD、NSP、LHP）、进度与失败（PR、LER）。但任务—输入矩阵稀疏，不能当成完整 4×4 因子设计；Table 6 明确说子集不必包含相同问题，差异不能隔离“加视角/加帧”的因果效应。

**12 个 VLM 的总准确率**（论文 Table 2）：Qwen3.5-9B 44.64%、Qwen3.5-4B 43.58%、Qwen3.5-2B 36.35%、HY-Embodied-0.5 32.06%、Qwen3-VL-4B 31.21%、InternVL3-2B 30.47%、RoboBrain2.0-7B 29.76%、Cosmos-Reason1-7B 28.73%、Qwen2.5-VL-3B 28.43%、Embodied-R1-3B 27.59%、PaliGemma-3B 25.28%、SmolVLM2-2.2B 24.71%。作者主张“更大、更新的模型通常更高”，但并非单调：Qwen3.5-2B 的 36.35% 高于 Qwen3-VL-4B 的 31.21%，说明代际与训练配方的影响可能大于参数量。

### 5.2 仿真 VLA 训练与评测

| 项目 | 设置 |
|------|------|
| 训练数据 | RoboTwin 50 任务；默认 550 demonstrations/任务 |
| 输入 | MV：3 视角 @ 当前；MVS：3 视角 × 3 时间点 = 9 图 |
| 时间偏移 | MVS：[-30,-15,0] @30fps = [-1.0,-0.5,0] 秒 |
| 训练更新 | 450,000 updates / seed 42 |
| 优化器 | AdamW；β=(0.9,0.95)，ε=1e-8，weight decay 1e-8 |
| 学习率 | VLM interface 1e-5；projectors 与 action model 1e-4 |
| 调度 | cosine decay；5,000 warm-up updates；最小 LR 5e-7 |
| 梯度裁剪 | 1.0 |
| 动作表示 | 绝对关节位置；horizon 50；维度 14 |
| Action-DiT | 宽度 1,024；16 heads × 64 维；depth 逐 backbone 匹配 LM depth |
| Flow | (α,β,s)=(1.5,1.0,0.999)；1,000 timestep buckets；训练重复 8 次；推理 4 步 |
| 评测 | RoboTwin full suite；50 任务 × 100 episodes；official protocol；最终 checkpoint at 450k |

**主结果**（论文 Table 13/14，MV → MVS 的 50 任务均值）：

| Backbone | MV 成功率 | MVS 成功率 | MVS−MV 增益 |
|----------|-----------|------------|-------------|
| SmolVLM2-2.2B | 76.08% | 82.44% | +6.36 pp |
| Qwen3-VL-4B | 72.72% | 77.74% | +5.02 pp |
| Qwen3.5-2B | 81.14% | 82.66% | +1.52 pp |
| Qwen3.5-4B | 79.40% | 88.38% | +8.98 pp |
| Qwen3.5-9B | 81.94% | 88.98% | +7.04 pp |

增益由 Table 13/14 相减得到。所有 5 个 backbone 的 MVS 都高于 MV，这是论文较稳的实测结果；但 MVS 同时增加图像数，不能单独归因于时序能力。

**相关分析**（论文 Table 3）：MV 策略下，成功率与 MV VQA 的 Pearson r=0.845，与 single-view VQA r=0.693，与全 Bench r=0.720；MVS 策略下，与 MVS VQA 的 Pearson r=0.694，与 single-view r=0.793，与全 Bench r=0.785。Spearman ρ 分别为 0.800（MV 行）和 0.900（MVS 行），但 5 点置换的 exact p 值为 0.133（MV 行）和 0.083（MVS 行），均未低于常规 0.05。**因此“正相关”是描述性的，不能当成强统计结论。**

### 5.3 真实机器人设置

论文**没有**做真实机器人闭环 VLA 评测。Bench 含真实数据源（AgiBotWorld、DROID、ViFailback），但那些数据只用于构造 VQA 题，不是策略部署。所有闭环成功率都来自 RoboTwin 仿真。这一点必须明确，不能把“真实数据出现在 Bench”误读成“真实机器人验证”。

### 5.4 外部验证

论文复用 VLM4VLA 已发表的 CALVIN ABC-D 结果，把 9 个已发表 backbone 在 VLM-VLA-Bench 上重新评测，比较能力分数与外部下游表现：

| 评测 | 8 backbone r | 8 backbone ρ | 9 backbone r |
|------|--------------|--------------|--------------|
| VLM4VLA general | – | – | 0.839 |
| RoboBench object | 0.8845 | 0.4762 | – |
| 本文 All | 0.9113 | 0.7381 | 0.8991 |
| 本文 MVS | 0.9409 | 0.7306 | – |

这是论文实测，但属于“复用已发表 VLA 结果”的外部比较，不是同一训练 recipe 的受控实验；backbone 集合、训练数据和下游协议都不同，存在混杂。

## 6. 能力与失败模式

### 6.1 能做什么

- **趋势预测**：在 5 个 backbone 内，匹配输入类型的 VQA 分数与闭环成功率同向；MV 的 Pearson r=0.845，MVS 的 Pearson r=0.694、Spearman ρ=0.900。作者主张 Bench 可作为 backbone 选型的参考信号，但限定在“匹配输入”与“这 5 个模型”内。
- **深层特征可定向**：单 projector patching 在 layer 28 达到 Q1 0.2369、Q2 0.2383，且 16/16 对在双向都向 donor 移动；浅层到 layer 18 的均值都低于 0.031。说明深层 projector 携带与动作方向相关的可干预信息。
- **通道部分对应**：Q1 的 predicted/observed VLA 通道 overlap 为 21.16%，随机 VLM 通道为 18.04%；Q2 为 15.05% vs 14.92%。Q1 有可见提升，Q2 几乎等于随机，说明“能力相关通道 → 动作敏感通道”的线性对应只在部分反事实类型上成立。
- **MVS 普遍提升**：5 个 backbone 的 MVS 成功率都高于 MV，增益 +1.52 到 +8.98 pp。
- **外部排名**：在复用 CALVIN 结果的比较中，本文 All 的 9 backbone r=0.8991，高于 VLM4VLA general 的 0.839；8 backbone 上 r=0.9113、ρ=0.7381，高于 RoboBench object 的 0.8845、0.4762；MVS 的 r=0.9409。

### 6.2 不能做什么/失败模式

- **统计功效弱**：相关分析只有 5 个 backbone，p=0.133/0.083，不能当成普遍定律；Spearman 高但 exact p 不显著，说明排序一致也可能由小样本造成。
- **Pearson 与 Spearman 方向不一致**：MVS 的 Pearson r 低于 MV（0.694 vs 0.845），但 Spearman ρ 更高（0.900 vs 0.800）。说“MVS 相关更弱”必须限定 Pearson；说“时序能力被低估”也只能是作者的解释，不是稳健统计结论。
- **干预效应绝对值小**：layer 28 的 q 约 0.24，只恢复约四分之一的反事实动作差异；不能写“projector 特征决定动作”。
- **Q2 通道预测几乎无提升**：15.05% vs 14.92%，说明指令角色交换下的通道对应关系很弱；作者也承认视觉位置交换的优势更大。
- **适配后表征可分性下降**：语言表征 5/5 下降，视觉表征 4/5 下降（Qwen3-VL-4B 例外 +4.90）。这说明适配会重组任务相关表征，不能用同一可分性指标追踪“能力是否保留”。
- **单一仿真 suite**：所有闭环结果来自 RoboTwin 50 任务；没有真实机器人闭环，没有其他仿真 suite 的外部复现。
- **backbone 家族偏 Qwen**：5 个中有 4 个是 Qwen 系列，外部有效性有限；SmolVLM2 的 VLM-VLA-Bench 总准确率最低（24.71%），但 VLA 闭环成功率最低的是 Qwen3-VL-4B（MV 72.72%、MVS 77.74%）；SmolVLM2 不能代表所有小模型。
- **训练 recipe 混杂**：action head 宽度和数据量会改变排序：4B 加宽 action head 后 MV 从 79.40% 到 82.32%，超过 2B 默认的 81.14%；2B 数据从 550 降到 275/任务后从 81.14% 降到 77.44%。训练预算只缩小 2B 与 4B 的差距（150k/300k/450k 为 8.38/3.34/1.74 pp），450k 时 2B 仍高于 4B。所以“更大 backbone 更好”不是无条件成立。
- **MVS 的图像数混杂**：MVS 是 9 图，MV 是 3 图；性能提升可能部分来自更多视觉 token，而不是历史信息本身。论文没有做图像数匹配的控制。
- **案例不能泛化**：2B 在颜色排序失败、9B 在尺寸排序失败，都是单案例；作者用它们说明“任务理解”和“精确执行”可能分离，但不能当统计证据。

### 6.3 隐含假设

1. **VQA 能力与操控能力近似线性相关**：论文用 Pearson/Spearman 衡量，但只有 5 个点，且 p 值不显著；线性相关不是因果。
2. **匹配输入子集的问题分布可比**：Table 6 明确说子集不必包含相同问题；因此“MV VQA 的 Pearson 相关高于 SV VQA”不是严格的受控比较；两者的 Spearman ρ 均为 0.800，不能概括为整体预测能力更强。
3. **单 projector patching 能代表“能力迁移”**：干预只改一个 projector 的输出，q 只测动作方向上的投影；它说明“可 steer”，不说明“自然训练中一定这样用”。
4. **通道位置可跨模型线性映射**：ridge 是线性探针；Q2 几乎无提升，说明这个假设在指令角色交换下很弱。
5. **RoboTwin 成功率可外推到真实机器人**：论文没有真实机器人闭环；仿真中的成功不等于真实部署的鲁棒性。
6. **相同训练 recipe 对每个 backbone 公平**：action head 宽度与数据量的补充实验已经显示排序会变；训练预算只缩小默认 2B 与 4B 的差距（150k/300k/450k 为 8.38/3.34/1.74 pp），并未改变排序；“相同 recipe”不是能力中性的。

## 7. 与相关工作对比

| 工作 | 能力评测 | 闭环 VLA 评测 | 多 backbone | 相关分析 | 机制分析 | 备注 |
|------|----------|----------------|-------------|----------|----------|------|
| RoboVLMs | 否 | 是 | 是 | 否 | 否 | 比较不同 backbone 的策略表现 |
| VLM4VLA | 否 | 是 | 是 | 是 | 否 | 把 VLM 分数与 VLA 表现关联 |
| VLANeXt / VLA-Adapter | 否 | 是 | 是 | 否 | 否 | 关注架构与训练配方 |
| Activation steering / VLA-Trace | 否 | 是 | 是 | 否 | 是 | 机制可解释性，但不直接连到能力评测 |
| Act2Answer | 是 | 是 | 是 | 否 | 是 | 同时做能力评测与机制 |
| 本文 VLM-VLA | 是 | 是 | 是 | 是 | 是 | 能力评测 + 相关 + 干预；但相关样本仅 5 个 |

**面试 Tip**：被问“VLM 越强，VLA 一定越强吗？”可以答：在这篇的 5 个 backbone、RoboTwin 50 任务设置下，匹配输入 VQA 与成功率正相关（MV r=0.845；MVS Pearson 0.694、Spearman 0.900），但样本只有 5 个、p 值不显著；机制上深层 projector patching 能把动作往反事实方向推（layer 28 q≈0.24，16/16 对），VQA 敏感通道也能部分预测动作敏感通道（Q1 21.16% vs 随机 18.04%），但 Q2 几乎无提升。所以是“有条件、部分迁移”，不是普遍定律。

## 8. 精读建议

- **值得精读原文的人**：
  1. 正在做 VLA backbone 选型的研究者/工程师：重点看 §4.3 的相关设计与 §6.3 的训练混杂，避免把“总榜分数”直接当选型依据。
  2. 做具身 VQA benchmark 的人：重点看 §3.1 的任务—输入矩阵与 §9.1 的题目构造，尤其是“子集不必相同、不能隔离因果”的警告。
  3. 做机制可解释性的人：重点看 §4.4 的 patching 与通道定位，注意 q 的绝对值很小、Q2 提升有限。

- **建议章节路径**：先读 §3.1 + Table 5 了解 Bench 覆盖 → 再看 §4.3 + Table 3 看相关分析 → 然后 §4.4 + Table 4 看干预 → 接着 §6.3 + Figure 6 看训练混杂 → 最后 §7.2 + Table 10 看外部验证。§2 相关工作可以快速扫过，§9 的题目构造按需查。

- **不值得精读的理由**：如果你不做机器人学习、不关心 VLA backbone 选型，或者只想要一个更强的新策略架构，这篇距离较远；读摘要和 §4.3 的关键数字即可。如果你已经熟悉 VLM4VLA、RoboVLMs 这类比较研究，本文的新增主要是“能力评测 + 干预”的组合，可按需看 §4.4。

---

[← Back to Theory](./README.md)

**论文链接**：https://arxiv.org/abs/2612.05699