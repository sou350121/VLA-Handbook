# CFG-DAgger：从纠正中学习，远离错误（CFG-DAgger: Learning from Corrections, Steering Away from Mistakes）

> ⚙️ 本文由 Moltbot 自动生成 | 2027-01-01
>
> **论文**: CFG-DAgger: Learning from Corrections, Steering Away from Mistakes
> **链接**: https://arxiv.org/abs/2612.51021
> **核心定位**: 把失败自主 rollout 的局部偏差当作负条件、专家纠正当作正条件，用同一个无 critic 的条件 flow policy 和测试时 CFG 抑制 VLA 微调后的漂移；在专家纠正稀缺时尤其有价值。

> 依据说明：本文只依据提供的 arXiv HTML v1 全文（arXiv:2612.51021v1，2026-12-31）撰写；该版本摘要与正文一致，未发现需要以候选摘要替代 PDF/HTML 正文的冲突。来源记录没有代码仓库，论文也未声明代码或数据开放。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 论文实测：在 7 个 RoboTwin 任务、固定 β=2.0 下，0% teleoperation 时仅靠失败 rollout，CFG-DAgger 比 SFT 高 +7.50pp；25% teleoperation 时 78.14%，高于 HG-DAgger 71.79% 和 RECAP 70.14%。 |
| 适合精读 | 如果你在做 VLA 交互式后训练、DAgger/纠错微调、flow policy 测试时引导，重点看 §4.1–4.3、§5.2 和 §5.4。 |
| 可以跳过 | 如果你只关心无失败数据的长程记忆、开放世界泛化或移动机器人，这篇距离中等。 |
| 落地可行性 | 中高（有条件）：需要能标出 pre-failure branch point t_b，并能回滚采集纠正；硬件反向回放只是近似恢复。 |
| 主要风险 | 依赖 t_b 质量与局部负窗口截断；β>1 每步要双前向；仿真主要结论来自单训练 seed、200 held-out scenes/task。 |

💡 **X-Ray 开场**

VLA flow policy 用模仿学习微调后，部署时会进入训练未覆盖状态并持续失败；失败自主 rollout 很便宜，专家接管纠正很贵。论文的发现是：不必把失败轨迹整段丢掉，也不必训练价值 critic，只要在失败前标一个分支点 t_b，把之后的局部偏差当负条件、把专家纠正当正条件，训练一个共享条件 flow policy，部署时用 classifier-free guidance 从负参考推向正预测。对 VLA 研究者，这意味着“失败数据”可以直接变成负条件监督，但前提是能可靠定位失败前兆并控制负窗口。

📍 **研究全景时间线**

```
2019 HG-DAgger：只在人工接管纠正上模仿，丢弃失败
        → 2025 π0.5：flow VLA 预训练基础
        → 2026 π*0.6/RECAP：critic + advantage 条件利用失败轨迹
        → 2026 CFG-DAgger（本文）：Rollback 局部负偏差 + CFG，无 critic
```

本文位置：把“交互纠错”与“失败负条件”合并到一个共享 flow policy；局限是仍需 t_b 标注、β>1 双倍前向、仿真单 seed。

## 1. 核心架构/方法总览

### 1.1 系统对比概览

本文实验中的策略共同设置：从预训练 π0.5 初始化并做 post-training；输入三路相机、本体状态和语言指令；输出未来 H=50 步动作 chunk。H=50 是**未来预测动作 chunk**，不是已观测历史窗口或记忆窗口。

| 方法 | 训练数据 | 额外模型/critic | 测试时引导 | 失败利用 | 代码/数据开放 |
|---|---|---|---|---|---|
| SFT | 初始 demonstrations | 无 | 无 | 不使用 | 未声明 |
| HG-DAgger | demonstrations + 专家纠正 | 无 | 无 | 丢弃失败自主轨迹 | 未声明 |
| RECAP | demonstrations + 纠正 + 完整失败轨迹；本协议也排除成功自主 rollout | SigLIP+Gemma-270M 价值 critic，做 advantage 条件 | 原生条件分支；论文物理实验用 r=∅ | 保留失败全轨迹，但受 critic 与阈值影响 | 未声明 |
| CFG-DAgger | demonstrations + 纠正进入 D+；局部失败偏差进入 D−；排除 nominal prefix、成功自主 rollout、回滚动作 | 无 critic | 共享条件 flow policy；用 r=− 或 r=∅ 与 β 引导 | 所有失败 rollout 都可提供局部负偏差 | 未声明 |

记忆机制逐模型归属：上述四种方法在本文中都没有显式长期记忆模块；它们以当前多视角观测、本体状态和语言为条件，预测未来动作 chunk。RECAP 额外有 value critic；CFG-DAgger 额外有正/负/无条件条件分支，但都不是历史记忆窗口。

### 1.2 关键机制

- **Rollback 数据采集**：失败 rollout 到达 t_end 前，操作者标出 pre-failure branch point t_b；保留 [t_b, min(t_b+H, t_end)) 的 chunk 起始帧作为负偏差 τ−。可选地在部分失败上回滚到 t_b，采集专家纠正。p_teleop 从 0% 到 100% 连续调节。
- **二值条件与 dropout**：正样本 I=1，负样本 I=0；训练时每个样本独立以 p=0.3 丢弃 indicator 到 I=∅，在同一套权重上诱导无条件分支。
- **CFG 测试时引导**：用正速度 v+ 与参考速度 v_r（r=− 或 r=∅）组合；β=1 退化为只用正分支，β>1 才做推开参考的引导。
- **无 critic 的局部信用分配**：不拟合价值函数，而是用 t_b 后的局部偏差窗口直接给负标签；这与 RECAP 用 N-step TD advantage 给全轨迹打标签不同。
- **理论落点**：作者证明两个参考都依赖同一个正源后验 η；在 population velocity 空间，无条件引导等价于被后验阻尼的负引导，β_eff 在 [1, β] 内。

⚡ **Eureka Moment**：失败 rollout 不必整段丢弃，也不必用 critic 估优势；把失败前分支后的局部偏差当负条件，和专家纠正的正条件放在同一个 flow policy 里，用 CFG 在测试时把速度推离负参考。

### 1.3 信息流/架构图

```text
数据采集（Rollback）
自主执行到失败 → 标记 t_b → 保存 [t_b, min(t_b+H, t_end)) 局部负偏差
                          └─ 可选：回滚到 t_b → 专家纠正
D+ = demonstrations + corrections
D− = 局部失败偏差窗口
排除：t_b 前 nominal prefix、成功自主 rollout、回滚动作

训练
D+ / D− → 共享条件 flow policy v_φ(x_t,t,o,l,I)
         I∈{1,0,∅}，indicator dropout p=0.3
         标准 flow-matching velocity loss，无 critic

部署
当前观测 o + 语言 l → 共享 velocity
   正分支 v+，参考分支 v− 或 v∅
   v_cfg = v_r + β(v+ − v_r)，β≥1
   10 步 Euler 积分 → 未来 H=50 动作 chunk → 机器人执行
```

## 2. 数学核心

📌 **Napkin Formula**：

```text
v_cfg = v_r + β(v_+ − v_r),  β ≥ 1,  r ∈ {∅, −}
```

目标：训练一个共享条件 flow policy，使正样本与负样本共享表示；测试时从参考分支向正分支外推，同时用负/无条件参考抑制失败模式。

核心公式：

```text
p_∅ = ρ p_+ + (1−ρ) p_−
v_+ − v_∅ = (1−η_t)(v_+ − v_−)
v_cfg^∅(β) = v_cfg^−(β_eff)
β_eff = 1 + (β−1)(1−η_t)

E_{π~}[A^+] ≤ m Δ + (1−m) ε
误差分解：e_cfg = e_+ + (β−1)(e_+ − e_r)
```

变量说明：

| 符号 | 含义 |
|---|---|
| v_+ | 条件 I=1 的正速度 |
| v_− | 条件 I=0 的负速度 |
| v_∅ | indicator dropout 后的无条件速度 |
| v_r | 测试时选择的参考速度，r∈{∅,−} |
| β | guidance scale；论文主结果固定 β=2.0，β=1 退回正分支 |
| ρ | 分支状态上正源数据占比 |
| η_t | 在流时间 t 给定中间状态与观测的正源后验 |
| m | branch state 上 π+ 的坏模式质量 |
| Δ, ε | 坏模式与好模式相对 Q* 的条件缺口 |

直觉：负引导和条件引导都在把概率质量从坏模式移向正模式，但无条件引导会被正源后验 η_t 阻尼；当正密度主导（η_t→1），β_eff→1，引导变弱。若坏模式质量 m 已经很小（例如 100% teleoperation），测试时引导的 headroom 也小；此时 β=1 联合训练带来的表示效应不属于该上界，作者明确说 β=1 的 joint-training 效应在理论边界之外。

作者主张与条件：Proposition 1 依赖 ρ(o)>0、正源后验 η 与优势 A+ 单调、r=− 时正源对负源有支撑且归一化常数有限等条件；论文没有声称这些条件在所有部署分布上自动成立。

## 3. 带数字走一遍：玩具例子

> 以下为**假设**二维动作例子，不是论文实测；仅用于验算公式方向与上界。

假设某 branch state 只有“好动作 G”和“坏动作 B”。令：

```text
p_+(G)=0.8, p_+(B)=0.2
p_−(G)=0.2, p_−(B)=0.8
ρ=0.5, β=2
```

则无条件目标：

```text
p_∅(G)=0.5×0.8+0.5×0.2=0.5
p_∅(B)=0.5
```

负参考重加权 w_−=(p_+/p_−)^(β−1)：

```text
w_−(G)=0.8/0.2=4
w_−(B)=0.2/0.8=0.25
归一后：
π~_−(G)=0.8×4 / (0.8×4+0.2×0.25)=3.2/3.25≈0.9846
π~_−(B)≈0.0154
```

无条件参考重加权 w_∅=(p_+/p_∅)^(β−1)：

```text
w_∅(G)=0.8/0.5=1.6
w_∅(B)=0.2/0.5=0.4
归一后：
π~_∅(G)=0.8×1.6 / (0.8×1.6+0.2×0.4)=1.28/1.36≈0.9412
π~_∅(B)≈0.0588
```

验算：两者都把好动作概率从 0.8 提高；负参考提升到 0.9846，强于无条件参考的 0.9412。再看 β_eff：好动作 η=0.5×0.8/0.5=0.8，坏动作 η=0.2，因此

```text
β_eff(G)=1+(2−1)(1−0.8)=1.2
β_eff(B)=1+(2−1)(1−0.2)=1.8
```

这与论文 Eq.10 的直觉一致：无条件引导在正密度高的好模式被阻尼，在坏模式附近保留更强推力。若设 Q*(G)=1、Q*(B)=0，坏模式质量 m=0.2、Δ=1、ε=0，则 π+ 的均值为 0.8；负引导后为 0.9846，局部增益 0.1846，不超过 Eq.11 上界 mΔ=0.2；无条件引导后为 0.9412，增益 0.1412。论文理论是 population 层面的 idealized reweighting，实际 neural velocity 只是近似。

## 4. 工程视角

- **训练成本**：仿真 post-training 4k–8k steps，100% teleoperation 最高 14k；物理 8k steps；有效 batch 128，AdamW，峰值学习率 2.5e-5，warmup 1k，gradient clip 1.0，EMA 0.99。RECAP 另有 critic：仿真 1,000 steps、物理 1,500 steps，需要额外价值模型。
- **推理成本**：10 步显式 Euler，Δt=0.1；β=1 只评估正分支，β>1 每个 Euler step 要评估正分支和参考分支，velocity 调用约翻倍。物理平台以 3Hz 请求 50 步 chunk，底层 30Hz 发布命令；异步 chunk-smoothing 控制器丢弃新 chunk 最多前 4 步并做线性插值。β>1 的额外前向是否影响 3Hz 推理预算，需要按具体模型与硬件测；论文没有给出毫秒级延迟表，这是部署前应补测的条件性分析。
- **窗口语义**：H=50 是未来动作 chunk 长度；负偏差窗口 [t_b, min(t_b+50,t_end)) 是最多 50 个 chunk 起始帧，每个起始帧预测完整 50 步 chunk，因此预测动作可到 t_b+98。它不是历史上下文，也不是记忆窗口。若讨论均匀采样 K 帧，首末跨度是 (K−1)×Δt；从当前参考 t 预测 t+1 至 t+H，终点距当前参考是 H×Δt。本文的 K=16 是离线诊断中每个 branch state 采样 16 个 chunk 来估计坏模式质量，不是训练时的记忆长度。
- **数据配比**：0% 与 25% teleoperation 使用嵌套 unpadded prefixes；25% 时 HG-DAgger 与 CFG-DAgger 共享 action normalization；100% 用完整 1:1 paired segments。负池不是越大越好：Handover Block 上 1:1 池峰值 69.5%，更大的 90/180 池降到 54.5%/58.0%，作者归因于正样本稀释。
- **工程约束**：负窗口应从 t_b 后截断，不能把整段失败轨迹都当负样本。Beat Block Hammer 上把局部 H=50 换成完整失败后缀后，β=2.0 从 86.0% 降到 71.5%；t_b 去掉后 Place Can Basket 从 82.5% 降到 72.5%。这说明“标哪里”和“截多长”是核心工程参数，而不是可忽略的标注细节。

## 5. 数据与评测

### 5.1 预训练与基础模型

所有方法从预训练 π0.5 初始化，在七个 RoboTwin 任务和三个物理双臂任务上做 post-training；论文没有重新预训练基础 VLA。仿真使用同一预训练 checkpoint、seed 42；RECAP 的价值 critic 单独训练，仿真 1,000 steps、物理 1,500 steps，视觉编码器为 SigLIP So400m/14，语言骨干为 Gemma 3 270M，输出 201-atom categorical head。

### 5.2 仿真评测

- 设置：7 个 RoboTwin 任务，每任务 200 个 canonical held-out scenes，共 1,400 matched scenes；每个场景一次 rollout；10 步 Euler；主结果固定全局 β=2.0，主要参考 r=−。
- 数据：仿真用 SimPT 自动标 t_b，恢复模拟器状态后查询 CuRobo 给出专家纠正；论文把这些自动纠正称为 teleoperation budgets。一个 SFT 共享部署轮收集完整失败池，100% neg，68–180 failures/task；所有方法排除成功自主 rollout。
- 预算：p_teleop∈{0%,25%,100%}；0% 和 25% 用嵌套 unpadded prefixes；100% 用完整 1:1 paired segments。论文用精确双侧配对 McNemar 检验，p 值反映每个训练 checkpoint 的测试场景方差。
- 主要实测：0% teleoperation，CFG-DAgger 71.21% vs SFT 63.71%，+7.50pp（p=1.86×10^−8）；但排除 Beat Block Hammer 后仅 +1.00pp（73.00% vs 72.00%，p=0.48），作者明确说增益主要集中在早期错误任务。25% teleoperation，CFG-DAgger 78.14%，HG-DAgger 71.79%，RECAP 70.14%；β=1 时为 75.57%，说明联合训练和 CFG 都有贡献。100% teleoperation，CFG-DAgger 87.86% 与 HG-DAgger 87.29% 基本持平（p=0.643），但 CFG-DAgger 在 β=1.0 仅 81.64%，作者解释为共享网络多分支容量分摊，β=2.0 抵消跨条件泄漏。
- β 扫描：25% teleoperation 下 5 个 β 值中 CFG-DAgger 为 74.79%–78.14%，均高于 HG-DAgger 71.79% 和 RECAP 各 β 的峰值 70.29%；oracle Best-5 为 79.07% 对 71.50%。这是测试场景上选 β 的上界，不是部署时可免费获得的结果。

### 5.3 真实机器人设置

- 平台：AgileX PiPER 双臂，两个 6-DoF follower，三路 Orbbec Dabai DC1 相机（一路顶置、两路腕部）；30Hz 记录 20 维末端执行器动作，策略以 3Hz 请求 50 步 chunk，底层 30Hz 执行，异步 chunk-smoothing，丢弃新 chunk 最多前 4 步。
- 数据：三个任务为 Ethernet insertion、cup stacking、block placement；每任务共享 100 条初始 demonstrations、200 条失败/回滚 rollout、25 条可选 Rollback 纠正，即 p_teleop=12.5%；人工现场标 t_b 并遥操作纠正。策略训练 8,000 steps，10 步 Euler，β=2.0；CFG-DAgger 用 r=−，RECAP 用原生 r=∅。
- 评测：每策略每任务 10 trials，共 30 trials；成功率为任务等权平均。论文实测 CFG-DAgger 66.7%（20/30），HG-DAgger 53.3%，RECAP 46.7%；progress 分数 77.6% vs 69.3% vs 62.0%。SFT 的 Ethernet 结果被省略（†）；cup stacking 与 block placement 的 SFT 成功率分别为 30.0%（3/10）与 10.0%（1/10），归一化进度分别为 58.0%（29/50）与 34.0%（17/50）；脚注中的 20.0%/46.0% 是这两项任务的 SFT 成功率宏平均与归一化进度均值，不能把 SFT 的 30 任务平均补成完整数字。
- 解读边界：这是每任务 10 trials 的小样本实测，且 hardware reverse replay 只能近似恢复移动物体或接触状态；论文也承认这一点。

## 6. 能力与失败模式

**能做什么（论文实测或作者明确报告）**

- 在专家纠正稀缺、失败 rollout 丰富时，用局部负偏差提升低预算表现；0% teleoperation 的 +7.50pp 主要来自早期错误任务。
- 在 25% teleoperation 下，扩大失败池到超过 1:1 配对，7 任务均值从 75.29% 提到 78.14%；但作者注明受失败池平衡影响。
- 在 100% teleoperation 下不优于 HG-DAgger，但能匹配其 ceiling；此时单分支 HG-DAgger 更省算力。
- 物理双臂三个任务上复现低预算优势，但样本只有 30 trials。

**不能做什么或风险**

- 不能在没有 t_b 标注的场景直接套用：论文限制明确说，若无法标失败起点，outcome critic 仍可能更合适。
- 负窗口截断很敏感：全失败后缀或错误 t_b 会把有效动作当负样本，导致 β=2.0 引导退化；Beat Block Hammer 上完整后缀从 86.0% 降到 71.5%。
- 大负池有任务依赖：Handover Block 上 1:1 池最好，扩大池反而下降；作者归因于正样本稀释。
- β>1 的速度误差会放大对比项：Eq.12 中误差为 e_+ +(β−1)(e_+−e_r)，当参考分支估计差时，随机有限样本方差会被放大。
- 仿真主要结果来自单训练 seed；配对 McNemar p 值只反映每个 seed 的测试场景方差，不等于跨训练 seed 的稳健性。
- 物理反向回放和物体状态恢复是近似的；人工标 t_b、遥操作纠正都是成本。

### 6.1 隐含假设

- 分支状态上正源占比 ρ(o)>0，且正源后验 η 与优势 A+ 单调；否则 Proposition 1 的改写与改进排序不成立。
- r=− 需要正源对负源有支撑且归一化常数有限；论文明确说这不需要有界密度比，但支撑重叠仍是条件。
- 专家纠正在 branch state 附近可视为近优；离线诊断用纠正动作作为正原型，坏模式质量 m 是代理指标，不等于真实 Q 值。
- 负偏差窗口确实主要覆盖“偏离后的错误动作”；如果窗口内仍含有效动作，或 t_b 抖动过大，对比方向会被污染。
- 共享网络能泛化到未见分支；25% teleoperation 下离线诊断显示约 26% 正支持来自泛化，但这不是对所有任务的保证。
- 作者理论覆盖 idealized test-time reweighting；β=1 的联合训练表示效应和神经有限样本收敛率不在理论界内。

## 7. 与相关工作对比

| 方法 | 关注点 | 架构/训练方式 | 失败利用 | 适用场景 |
|---|---|---|---|---|
| HG-DAgger | 人在回路纠错 | 只模仿专家纠正，丢弃失败自主段 | 不利用 | 纠正充足、希望单分支简单部署 |
| RECAP | 用失败轨迹做 advantage 条件 | 价值 critic + 条件策略；全轨迹标签 | 利用，但受 critic 与阈值影响 | 能训练 critic、失败率不过高 |
| FlowPRO | rollback 干预 + 偏好优化 | reference-relative preference、反事实对等；不是本文实测基线 | 利用 rollback 干预 | 偏好式后训练路线 |
| CFG-DAgger | 失败负条件 + 测试时 CFG | 无 critic，共享条件 flow policy；局部分支窗口 | 直接利用所有失败局部偏差 | 纠正稀缺、能标 t_b、可接受 β>1 双前向 |

面试 Tip：被问“这篇和 HG-DAgger/RECAP 的区别”时，答一句：HG-DAgger 只学纠正、丢掉失败；RECAP 用 critic 给失败打 advantage；CFG-DAgger 不要 critic，把失败前分支后的局部偏差当负条件，用同一个 flow policy 的 CFG 在测试时推开负参考，因此低预算强、但依赖 t_b 和质量可控的负窗口。

## 8. 精读建议

- **值得精读原文的人**：做 VLA 交互式后训练的研究者；要在现有 flow VLA 上做在线纠错微调的工程师；研究 classifier-free guidance 如何用于策略改进的人。
- **建议章节路径**：先读 §4.1–4.3 理解 Rollback 与 CFG 理论，再看 §5.2/表 1 和 §5.4 的负池/窗口消融，最后看 §6 限制与附录 A/B 的训练细节。若只关心数字，可先看表 1、表 2、表 3、表 4。
- **不值得精读的理由**：如果你不做机器人学习、只需要通用扩散模型 CFG，或无法获得失败前分支标注与回滚能力，读摘要和 §6 即可。

---

[← Back to Theory](./README.md)

关键引用：论文全文 https://arxiv.org/html/2612.51021