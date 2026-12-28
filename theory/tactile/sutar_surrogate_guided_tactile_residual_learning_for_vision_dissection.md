# SuTaR：让 VLA 学会“触觉如何改动作” (SuTaR: Surrogate-Guided Tactile Residual Learning for Vision-Language-Action Models)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-28
>
> **论文**: SuTaR: Surrogate-Guided Tactile Residual Learning for Vision-Language-Action Models
> **链接**: https://arxiv.org/abs/2612.40558
> **核心定位**: 在有限触觉演示下后训练已预训练 VLA：用训练期 surrogate 搜索触觉残差候选，再由当前策略验证，将“真正降低 flow-velocity 误差的残差”变成 adapter 的显式监督；部署时丢弃 surrogate 和搜索。
> **来源说明**: 本笔记依据 arXiv:2612.40558v1 的论文正文（读取其 HTML 版；页眉日期 2026-12-24），所有数字取自正文 Table 1–4 与 Appendix A–D。候选摘要为截断片段，未用于补写正文主张。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|---|---|
| 核心结论 | SuTaR 把“中间触觉残差”从只有动作级梯度，升级为“策略验证过的显式回归目标”；仿真六任务均值 72.0%（GR00T 基线 47.3%）、69.0%（SmolVLA 基线 27.2%）；真机三任务均值 62.7%，TRA-G 49.3%，GR00T 26.7%。 |
| 适合精读 | 做触觉 VLA 后训练、tactile adapter、残差学习、训练期验证监督的人，重点看 §3.1–3.4、§4.2–4.4、Appendix A.2–A.3。 |
| 可以跳过 | 只关心大规模预训练、开放世界泛化或移动/人形全身控制的人，这篇覆盖范围较窄。 |
| 落地可行性 | 中：部署不增加 surrogate/search，只保留 adapter；但训练需要候选搜索，且每个迭代共两次策略前向（native forward 与用于验证所选候选的 modified forward，后者不是额外第三次前向），真机只验证 SuTaR-G 三个任务。 |
| 主要风险 | 验证目标是短程 flow-velocity 误差，不等于任务成功；真机每任务仅 25 trials，CF 为作者手工标注；本次来源未给出可核验代码仓库 URL。 |

💡 **X-Ray 开场**
这篇论文解决的是：已有 VLA 在接触密集任务上，触觉特征“到底该如何修改动作预测”缺少直接监督。作者的办法是：先让响应 surrogate 搜一个候选触觉残差，再用当前策略的真实前向验证它是否降低速度预测误差；通过的候选残差被固定成 adapter 的学习目标。对 VLA 研究者而言，关键意义是：触觉不只是额外输入，而是被训练成“经策略验证的中间特征修正”。

📍 **研究全景时间线**

```
2025  T3 / Transferable Tactile Transformers 提供可复用触觉表征
   → 2026  UniVTAC 仿真基准、FTP-1 通用触觉策略
   → 2026-12  SuTaR：把 surrogate 搜索 + 当前策略验证用于触觉残差后训练
   → 当前局限：6 个仿真任务 + 3 个真机任务；无显式接触历史；未验证更广平台
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 模块 | 输入/输出 | 时序/频率 | 训练 vs 推理 | 逐模型归属 |
|---|---|---|---|---|
| 冻结触觉编码器 | 每张 tactile image → 一个全局 tactile token；序列 T 保留每个传感器视图 | 每个当前触觉视图编码一次 | 训练、推理都使用；论文称 frozen T3 tactile features | SuTaR-G 与 SuTaR-S 共用该设置 |
| 触觉 adapter | H_l 与 T 做 cross-attention，门控后得到 R_l，再加回 H_l | 4 个注入块 M=4 | 训练学习；推理保留 | SuTaR-S 注入块（zero-based）5、7、9、11；SuTaR-G 为 10、14、18、22 |
| 响应 surrogate | 上下文 C 与候选坐标 q → 预测 ΔV_hat(q) | 训练期按候选评估 | 仅训练；部署丢弃 | 两个变体均为 width 128；独立优化器 AdamW，学习率 3×10^-4 |
| 候选搜索与验证 | 搜索 q_hat；modified forward 得到 V(q_hat)、H_l(q_hat)、R_l(q_hat) | 训练期每个样本 | 仅训练 | 搜索 12 步、Adam 步长 0.05；随机比例 0.2；验证由 modified forward 完成，相对于 surrogate 搜索需额外一次真实策略前向，即每迭代两次策略前向中的第二次 |
| VLA 策略 | 观测 o、触觉 T、噪声动作 X_t、时间 t → flow velocity | 动作 chunk 预测 | 训练与推理 | SuTaR-G 基于 GR00T N1.7-3B；SuTaR-S 基于 SmolVLA（SmolVLM2-500M-Video-Instruct） |

> **逐模型提醒**：SuTaR-G 和 SuTaR-S 共享冻结 T3 编码器、4 个注入块、32 维搜索坐标、width-128 surrogate，但注入块位置不同。真实机器人实验只评估 SuTaR-G、GR00T 和 TRA-G；SuTaR-S 只在仿真中评估。论文未在正文逐一列出除 adapter 外的 VLA backbone 哪些参数启用或冻结，只能确认：L_rt 只更新 adapter，L_fm 更新“被启用的策略参数”。

### 1.2 关键机制

- **残差不是动作残差**：SuTaR 加的是中间 action-expert hidden state 上的特征残差 R_l，不是单独输出触觉动作，也不是直接修正最终动作。原始 action readout 保持不变。
- **为什么需要 surrogate**：如果每个候选都调用当前策略，评估成本高；surrogate 在固定上下文 C 下预测候选修改会怎样改变 flow velocity，从而把搜索放在低成本网络上完成。
- **为什么还要策略验证**：surrogate 只是近似。当前策略对选中的联合候选做一次 modified forward，直接测 D(q_hat) 是否相对 D(0) 降低；只有通过阈值 η 的候选才成为 adapter 监督目标。被拒绝的候选仍用于训练 surrogate，让它看到“无效修改”的响应。
- **为什么在候选 hidden state 上拟合**：前面的残差会改变后续层的 H_l，因此 adapter 必须在 H_l(q_hat) 这种输入上学完整残差 R_l(q_hat)，否则会存在输入分布错位。
- **门控 cross-attention**：池化后的触觉特征只控制 gate，cross-attention 保留各传感器 token；不是把所有触觉信息压成一个门控值。

⚡ **Eureka Moment**：THE 关键洞见是——用当前策略的真实响应，把“候选触觉残差”筛选成“可监督的中间残差目标”；这样 adapter 不再只靠最终动作误差反推自己该输出什么。

### 1.3 信息流/架构图

```text
(o, T, A, E, t)
      │
      ▼
Native forward（q=0）
  ├─ V(0), H_l(0), R_l(0)
  ├─ L_fm
  └─ 编码上下文 C_l（policy features detach）
      │
      ▼
Surrogate 搜索 q_hat ∈ Q
  ΔV_hat(q) = N_psi(C, s ⊙ q) - N_psi(C, 0)
      │
      ▼
Modified forward（只多一次策略前向）
  ├─ V(q_hat), H_l(q_hat), R_l(q_hat)
  └─ 验证：D(q_hat) ≤ (1-η) D(0)
      │
      ├─ 通过 α_i=1 → L_rt 监督 adapter
      └─ 所有有效候选 → L_surr 监督 surrogate

部署：只保留 adapted policy + adapters；surrogate、候选搜索、验证全部丢弃
```

## 2. 数学核心

📌 **Napkin Formula**：把“策略验证过的触觉残差”变成 adapter 监督：

```text
q_hat ← 在 surrogate 上最小化速度误差；若当前策略验证 D(q_hat) 降低 ≥ η，则把完整残差 R_l(q_hat) 回归给 adapter
```

### 2.1 Flow matching 与触觉残差接口

```text
X_t = (1 - t)·A + t·E
U = E - A
L_fm = E[ || V(0) - U ||_M^2 ]
```

其中 A 是演示动作 chunk，E 是高斯噪声，t 是 flow time；M 是有效动作条目的二值 mask；V(0) 是不加外部残差修改的原生预测。

```text
R_l = G_phi_l(H_l, T) = g_l(T) · CA_l(H_l, T)
H'_l = H_l + R_l
```

R_l 是第 l 个注入块的触觉残差；g_l(T) 由可用触觉 token 平均、线性层和 sigmoid 产生；CA_l 是 cross-attention。M=4。

```text
δR_l(Q_l) = s_l · Q_l · P_l^T
Q = { q : RMS_H(Q_l P_l^T) ≤ ρ, l=1..M }
```

候选只在每个位置的 r 维子空间搜索；s_l 是原生残差 R_l(0) 在有效位置和通道上的 RMS 尺度（下限 10^-3）；ρ=0.1，r=32。

### 2.2 替代目标、验证与监督

```text
ΔV_hat(q) = N_psi(C, s ⊙ q) - N_psi(C, 0)
q_hat ≈ argmin_{q∈Q} || V(0) + ΔV_hat(q) - U ||_M^2
```

```text
D_i(q) = || V_i(q) - U_i ||_{M_i}^2
α_i = 1[D_i(0)>0] · 1[D_i(q_hat_i) ≤ (1-η) D_i(0)]
```

```text
L_surr = (1/|V_valid|) Σ_{i∈V_valid} || ΔV_hat_i(q_hat_i) - sg[V_i(q_hat_i)-V_i(0)] ||_{M_i}^2
L_rt   = (1/(B M)) Σ_i Σ_l α_i || (G_phi_l(H_iℓ(q_hat_i), T_i) - sg[R_iℓ(q_hat_i)]) / s_iℓ ||_{H_i}^2
L_policy = L_fm + 0.1 · L_rt
```

| 符号 | 含义 | 直觉 |
|---|---|---|
| q | 所有注入块候选坐标的拼接 | 搜索的是“如何改中间残差” |
| C | 原生 hidden、归一化残差、预测速度、flow time 的上下文 | 让 surrogate 知道当前动作专家处于什么状态 |
| α_i | 验证通过标记 | 只有降低预测误差的候选进入 L_rt |
| sg | stop-gradient | 残差目标和策略特征不回传策略；L_rt 只更新 adapter |
| η | 相对误差降低阈值 | 论文实现 η=0.2；D(q_hat) 至少降到 0.8·D(0) |

**直觉**：L_fm 只告诉 adapter“最终速度错了”，但不告诉中间残差应该是什么。SuTaR 让 surrogate 搜候选，让当前策略测真实误差；通过验证的完整残差成为固定 target，于是 adapter 直接学“在这个 hidden state 上应该加多少、加什么方向”。

**作者附录中的条件性分析（不是实测保证）**：

```text
D(0) - D(q) = -2 <B, ΔV>_M - ||ΔV||_M^2
```

其中 B=V(0)-U、ΔV=V(q)-V(0)。它说明：候选响应必须在足够大的程度上抵消原生误差，才能带来正增益。若 surrogate 响应误差为 E_s，则预测分数误差满足：

```text
|D_hat(q) - D(q)| ≤ 2 sqrt(D(q)) · δ + δ^2,  当 ||E_s||_M ≤ δ
```

因此 surrogate 可能反转小增益判断；这正是需要当前策略验证的原因。另在固定 X_t、t 下，A_hat=X_t-tV，有：

```text
||A_hat - A||_M^2 = t^2 · ||V - U||_M^2
```

所以固定 t 时，速度误差降低会同步降低一步端点误差；但这只是短程条件关系，不是任务成功保证。Appendix A.3 还给出近似拟合误差传播条件：在 η=0.2 时，若更新后的策略仍要保留已验证增益，误差余量约为原生速度误差的 10.6%，这是充分条件而非实验结论。

## 3. 带数字走一遍：玩具例子

> 以下为**假设的 1D 数值例子**，用于验算公式，不是论文实验数据。

假设只有一个被 mask 的动作分量，原生速度误差 B=V(0)-U=1.0。当前候选带来真实响应 ΔV=-0.4。

```text
D(0) = 1.0^2 = 1.00
D(q) = (1.0 - 0.4)^2 = 0.36
Eq(15): 增益 = D(0)-D(q) = 1.00-0.36 = 0.64
右边验算：-2·1.0·(-0.4) - (-0.4)^2 = 0.80-0.16 = 0.64 ✓
```

若 η=0.2，验证阈值是 0.8·D(0)=0.80；0.36≤0.80，因此 α=1，候选通过，且相对误差降低 64%。

再看端点关系：若 t=0.5，则

```text
原生端点误差平方 = t^2·D(0) = 0.25·1.00 = 0.25
候选端点误差平方 = t^2·D(q) = 0.25·0.36 = 0.09
```

相对降低仍是 64%，因为 t 固定。

再看 surrogate 误差：假设 surrogate 对 ΔV 的误差 E_s=+0.3，预测 ΔV_hat=-0.1，则预测误差 D_hat=(1-0.1)^2=0.81；预测与真实差为 0.81-0.36=0.45。按 Appendix Eq(16) 右边验算：

```text
2·(B+ΔV)·E_s + E_s^2 = 2·(1.0-0.4)·0.3 + 0.3^2 = 0.36+0.09 = 0.45 ✓
```

如果 E_s 更大到 +0.5，预测 ΔV_hat=+0.1，D_hat=(1+0.1)^2=1.21，surrogate 会误以为候选变差；但真实 D(q)=0.36 仍更好。这说明 surrogate 只负责“提议”，当前策略的真实前向负责“裁决”。

## 4. 工程视角

| 问题 | 论文给出的设置 | 工程含义 |
|---|---|---|
| 部署额外计算 | 仅保留 adapted policy 和 adapters；surrogate、搜索、验证丢弃 | 部署接口接近原 VLA；代价转移到训练期 |
| 训练额外前向 | 每个训练迭代共两次策略前向：native forward，以及对选中的联合候选执行 modified forward 验证；后者就是第二次前向，不是在两次之外再加一次 | 验证成本固定为“相对于 surrogate 搜索、每个选中候选一次真实策略前向”，不随搜索迭代数线性增长 |
| 搜索成本 | surrogate 上 12 步 Adam；随机比例 0.2；坐标 rank=32；半径 ρ=0.1 | 维度被投影压缩；但搜索空间只覆盖低维子空间，不是全 hidden 空间 |
| 触觉编码 | 冻结 T3；每传感器视图一个 token；adapter 用 cross-attention + gate | 不重新训练大触觉编码器；适合“有限演示 + 复用表征”的设置 |
| 训练规模 | 仿真每任务 50 个演示、20,000 steps、batch 64、chunk 50；真机每任务 40 个演示、50-action chunk | 这是每次任务级 post-training 的设置，不是全量预训练 |
| 真机执行频率 | 50-action chunk 中先执行前 30 个动作，30 Hz，然后重新观测 | 约 1.0 s 后重新观测；不是把整个 50 步未来 chunk 当作历史记忆 |
| 时序边界 | 输入是当前观测与当前 tactile image；动作 chunk 是未来预测区间 | H=50 是 chunk length，不是历史上下文长度或记忆窗口；论文没有显式接触历史缓存，Limitations 反而把 contact history 列为未来工作 |

**部署约束**：SuTaR 的控制频率收益来自“推理时不用搜”。但训练期的验证前向、surrogate warm-up（5,000 policy steps）、最少 64 次 surrogate updates、以及每个任务的演示微调，都是实际工程成本。对于低算力真机部署，需先确认冻结触觉编码器和 4 个 adapter 的显存/延迟是否可接受；论文未给出具体延迟测量，不能将训练成本等同于部署成本。

## 5. 数据与评测

### 5.1 仿真设置

- **任务**：6 个 UniVTAC 接触依赖任务：Lift Bottle、Pull-out Key、Lift Can、Put Bottle in Shelf、Insert Hole、Insert Tube；沿用原始成功标准和动作预算，其中 Lift Can、Put Bottle in Shelf 为 300 actions。
- **训练**：每任务 50 个演示；20,000 steps；batch 64；chunk length 50。输入包括机器人状态、头部相机图像、任务指令；Lift Can 和 Insert Tube 额外使用腕部相机。TRA 与 SuTaR 每个夹爪 pad 用冻结 T3 编码一张 tactile image。
- **评测**：每个方法每个任务 100 trials；六任务等权平均；每个控制步查询策略，并用 temporal ensembling 对重叠 action chunk 的预测做指数加权平均后执行当前步。
- **对比**：GR00T、SmolVLA 无触觉基线；TRA-G/TRA-S 为“与 SuTaR 共享部署触觉架构，但只用 flow supervision 的 tactile residual adaptation”；SuTaR-G/SuTaR-S 额外加入策略验证的残差目标。Table 1 还包含带 * 的 published results（ACT、π0.5、UniVTAC-ACT、Tactile-VLA、FTP-π0.5、FTP-1），这些不是本文统一重跑的设置。

| 方法 | 六任务均值 | 说明 |
|---|---:|---|
| SmolVLA | 27.2% | 无触觉 |
| TRA-S | 40.0% | SmolVLA 上的 tactile residual adaptation，仅 flow supervision |
| SuTaR-S | 69.0% | 相对 SmolVLA +41.8 个百分点；相对 TRA-S +29.0 个百分点 |
| GR00T | 47.3% | 无触觉 |
| TRA-G | 60.2% | GR00T 上的 tactile residual adaptation |
| SuTaR-G | 72.0% | 相对 GR00T +24.7 个百分点；相对 TRA-G +11.8 个百分点 |

关键任务表现（论文 Table 1）：SuTaR-G 在 Insert Hole 98%、Insert Tube 100%、Lift Bottle 100%，但 Put Bottle 仅 36%、Lift Can 43%；SuTaR-S 在 Insert Hole 94%、Insert Tube 100%，Put Bottle 18%、Lift Can 38%。作者指出 Put Bottle 与 Lift Can 的许多失败在 300-action 预算处超时，完成速度会限制接触修正带来的收益。

### 5.2 真实机器人设置

- **平台**：Bottle Uprighting、Peg Insertion 使用 UR 单臂平台；Cable Connection 使用 Tianji 双臂平台；均配 Xense visuo-tactile gripper。单臂任务单臂两个 tactile token，双臂任务四个 tactile token。
- **训练**：所有策略每任务 40 个演示；50-action chunk；执行前 30 个动作、30 Hz，随后重新观测。
- **评测**：每个方法每个任务 25 trials；Bottle 位置随机化，Peg 与 Cable 使用固定初始配置。Peg Insertion：23 mm peg 插入 25 mm 孔至少 10 mm，90 s 内完成，直径间隙 2 mm。CF 是作者手工标注的“失败 trial 中出现指定接触相关动作错误”，每 trial 最多计一次，是全部失败的子集。
- **比较范围**：只比较 SuTaR-G、GR00T、TRA-G；没有 SuTaR-S 真机结果。

| 方法 | Bottle SR / CF | Peg SR / CF | Cable SR / CF | Overall 均值 | Total CF |
|---|---:|---:|---:|---:|---:|
| GR00T | 32 / 13 | 40 / 15 | 8 / 16 | 26.7% | 44 |
| TRA-G | 60 / 4 | 64 / 7 | 24 / 9 | 49.3% | 20 |
| SuTaR-G | 68 / 2 | 84 / 3 | 36 / 4 | 62.7% | 9 |

作者报告 SuTaR-G 相对 TRA-G 在三个任务上均提升：Bottle +2 个成功 trial、Peg +5 个、Cable +3 个；Total CF 从 20 降到 9。注意 25 trials/任务的统计粒度很细，1 个 trial 就是 4 个百分点。

### 5.3 消融

| 变体 | 仿真均值（SuTaR-S 变体） | 真机均值（SuTaR-G 变体） | 含义 |
|---|---:|---:|---|
| SuTaR | 69.0% | 62.7% | 完整方法 |
| Random search | 44.0% | 52.0% | 保留验证和残差目标，但用随机候选替代坐标优化 |
| Residual-only context | 42.7% | 38.7% | 去掉 surrogate 上下文中的 hidden state 和预测速度，只留残差信息 |

作者据此主张：候选优化和策略上下文都重要；residual-only 在真机上甚至低于 TRA-G。该结论来自消融设置，不是对所有替代搜索器的普适证明。

### 5.4 历史帧与未来预测帧

本文没有把连续历史帧作为显式输入来定义记忆窗口。输入是当前视觉、语言、机器人状态和当前触觉 token；动作 chunk 是从当前参考生成的未来动作预测。仿真 H=50、真机 50-action chunk 都不应被解释成“历史上下文长度”或“接触记忆窗口”。论文的 Limitations 明确把 contact history 和后续任务进展列为未来方向，说明当前方法没有建模显式接触历史。

## 6. 能力与失败模式

**能做什么**：
- 在有限触觉演示下，把冻结触觉编码器的特征接入 flow-matching VLA 的 action expert；适合插入、抓取释放、插销/连接器等需要接触修正的任务。
- 通过训练期策略验证，筛出真正降低 flow-velocity 误差的中间残差；部署时不运行 surrogate 和候选搜索。
- 同一接口可用于 GR00T 和 SmolVLA 两个 backbone，并分别报告仿真结果；SuTaR-G 在三个真机任务上报告提升。

**不能做什么/仍会失败**：
- 速度预测误差降低不等于操作成功；作者在 Limitations 明确承认“lower prediction error does not guarantee successful manipulation”。
- Fig. 5 展示“有触觉输入仍失败”：例如 Peg 插入中，策略可能在有效接触前反复调整而不推进；Cable 连接中，触觉图像同时受抓取和对接影响，视觉相似信号可能对应不同修正需求。
- Put Bottle、Lift Can 等任务受 300-action 预算和时间效率限制；接触修正不能弥补所有完成速度问题。
- 真机只覆盖三个任务、每任务 25 trials，CF 依赖作者手工标注；不能外推到移动操作、人形全身控制或更多传感器配置。
- 没有显式接触历史，也没有报告触觉记忆机制；连续未来 chunk 只是预测区间，不是历史缓存。

### 6.1 隐含假设

1. **冻结触觉 token 足够**：假设 T3 编码器的全局 token 已保留足够接触信息，且跨任务可迁移；论文没有系统比较不同触觉编码器或 token 选择。
2. **低维残差子空间包含有用修正**：搜索被限制在 r=32、半径 ρ=0.1 的子空间；如果有效修正落在该子空间之外，候选搜索本身就会失效。
3. **局部验证能代表性反映动作质量**：验证是在固定 X_t、t 下比较 flow-velocity 误差；一步端点关系成立，但多步闭环、接触时序和任务成功并不由该条件保证。
4. **surrogate 上下文足以预测有限修改**：即便使用 detached hidden、归一化残差和预测速度，surrogate 仍可能对小增益判断产生反转；论文用当前策略验证缓解，但没有证明候选搜索覆盖所有有效模式。
5. **当前触觉观测足够**：方法没有显式历史接触状态；假设当前 tactile image 与当前状态足以产生修正，这与论文未来工作方向存在张力。

## 7. 与相关工作对比

| 方法/路线 | 触觉进入方式 | 训练监督 | 部署额外计算 | 适用场景 |
|---|---|---|---|---|
| GR00T / SmolVLA 无触觉 | 不接入触觉 | 动作模仿 / flow matching | 无 | 视觉与本体感知足够的任务 |
| TRA-G / TRA-S | 中间 action-expert 残差 adapter | flow supervision 反传 | 保留 adapter | 触觉残差基线；与 SuTaR 共享部署架构 |
| SuTaR-G / SuTaR-S | 同样的中间残差 adapter，但加 surrogate 搜索与策略验证 | L_fm + 0.1·L_rt，L_rt 只监督通过验证的完整残差 | 部署仍只保留 adapter；surrogate/search 丢弃 | 有限触觉演示下的接触密集后训练 |
| 触觉作为额外输入或执行时修正的相关路线 | 额外模态 token、内部条件、执行时反馈等 | 取决于各自方法 | 取决于部署设计 | 论文 Related Work 中的不同融合范式；本文不将它们与 SuTaR 做统一实验对比 |

**面试 Tip**：被问“SuTaR 相比 TRA 到底多了什么”，不要只答“加了 surrogate”。要答：TRA 只有 flow matching 的最终误差反传到 adapter，中间残差没有显式目标；SuTaR 用 surrogate 提议候选、当前策略验证候选，并把通过验证的完整残差在候选 hidden state 上固定成 adapter 的回归目标，部署时再把 surrogate 和搜索删掉。

## 8. 精读建议

- **值得精读原文的人**：做触觉 VLA 后训练的研究者；设计 tactile adapter 或中间层残差监督的工程师；需要“训练期搜索 + 策略验证”这一类监督构造方法的人。
- **建议章节路径**：先读 §3.1–3.4 和图 2–4，抓住两个前向与三类损失；再看 §4.2–4.4 和 Table 1–3；若要做复现，读 Appendix A.2–A.3 的验证/拟合误差分析，以及 Appendix B–D 的搜索、仿真和真机设置。Related Work 可略读。
- **不值得精读的理由**：不做机器人学习、只关心大规模预训练或开放世界泛化的人；或只想知道“有没有提升”的人，读摘要和 Table 1–3 即可。论文的贡献集中在训练期残差监督机制，而不是新 VLA backbone 或大规模触觉预训练。

---

**关键引用**：[论文](https://arxiv.org/abs/2612.40558) · [HTML 正文](https://arxiv.org/html/2612.40558)

[← Back to Theory](./README.md)