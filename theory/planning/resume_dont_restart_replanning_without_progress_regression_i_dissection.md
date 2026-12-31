# 续接而非重启：动作分块机器人策略的无进度回退重规划 (Resume, Don't Restart: Replanning without Progress Regression in Action-Chunked Robot Policies)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-31
>
> **论文**: Resume, Don't Restart: Replanning without Progress Regression in Action-Chunked Robot Policies
> **链接**: https://arxiv.org/abs/2612.46317
> **核心定位**: 识别 action chunking 部署中的 progress regression：每次换新 chunk 都重启到首动作，会重复已命令动作；提出 training-free 的 ChunkResume，在换块时估计并跳过重复前缀，只在计划变化或跟踪丢失时提前切换。
>
> **来源核对**：本文只依据 arXiv:2612.46317v1 HTML 正文与其中摘要（页面标注 2026-12-29）。来源记录的候选摘要片段在“regpla”处截断；未发现需要以候选摘要替代正文的冲突，因此不用截断片段补写主张。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 作者实测：位置执行器 tracking lag 会让新 chunk 开头重复旧命令；ChunkResume 通过 chunk alignment 与 tracking alignment 决定“是否换块、从第几个动作续接”，恢复短 horizon 重规划的大部分速度损失。 |
| 适合精读 | 做 ACT/Diffusion Policy/VLA action chunk 执行、异步推理、RTC 部署、机器人重规划循环的人，重点看 §3.2、§3.3、§4.5、§4.7。 |
| 可以跳过 | 只关心模型预训练、数据集规模或端到端新 VLA 架构的人，这篇主要是执行层策略。 |
| 落地可行性 | 高（作者报告 training-free、CPU 单次查询约 0.15 ms、<0.5% 的 33 ms 控制步）；但强依赖绝对 joint-position 动作和位置执行器。 |
| 主要风险 | 证据集中在双机械臂仿真与单臂真机、ACT/π0.5/π0 的有限设置；delta/velocity、torque/impedance 控制未必同样成立；异步推理仍可能需要 RTC。 |

💡 **X-Ray 开场**：这篇论文问的是：为什么 action chunk 明明预测了未来动作，短 execution horizon 反而更慢？论文发现，控制器读完新观测时，机械臂的观测状态还落后于已命令状态；从这个滞后观测重规划，新 chunk 会从旧动作重新开始，于是每次换块都“倒退几步”。对 VLA 研究者意味着：重规划频率不是唯一变量，**从新 chunk 的哪个动作开始执行**同样关键。

📍 **研究全景时间线**

```
[2023] ACT / Diffusion Policy 推动 action chunk 预测
   → [2025] π0.5、RTC 等关注 VLA 与异步执行延迟
   → [2026] ChunkResume（本文 v1）：指出 progress regression，执行层续接
   ← 当前位置：training-free 执行策略，不改策略权重
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

先按模型归属说明，避免把不同模型的 chunk、检查点和实验设置混在一起。ChunkResume 本身是**执行层、training-free、策略无关**的方法；ACT、π0.5、π0 是被它改造执行方式的策略，不是 ChunkResume 训练出的模型。

| 模型/运行层 | 论文中的归属与证据 | 预测 chunk H | 查询/执行设置 | 数据与训练范围 |
|---|---|---|---|---|
| ACT（DuoBench） | action-chunk transformer；附录称 single-layer ACT，推理确定性；仅在适配 AAC 基线时从 CVAE 先验采样 M=20 个 latent 用于选择 horizon，实际仍执行 z=0 chunk，ChunkResume 消融未使用该采样 | 100 actions | 固定 horizon：短 10、中 30、长 100；ChunkResume 每 10 control steps 查询 | DuoBench released checkpoints；仿真评测不再训练 |
| π0.5（DuoBench） | flow/采样型 VLA；论文提到 sampling、denoising、guidance | 50 actions | 固定 horizon：短 15、中 30、长 50；ChunkResume 每 15 control steps 查询 | DuoBench released checkpoint；仿真评测不再训练 |
| ACT（ALOHA） | 原始 ACT checkpoints | 100 actions | restart 与 ChunkResume 同 s；比较 s=5、10、20、50 | ALOHA released checkpoints；不再训练 |
| π0（ALOHA） | 原始实现与 observation processing；flow 模型 | 50 actions | 比较 s=5、10、25 | 作者发布的 Transfer Cube checkpoint；不再训练 |
| π0.5（真机） | 6-DoF reBot B601-RS，30 Hz，joint-position control；异步推理约 180 ms，即 5–6 control steps | 正文未给实机 H | RTC 与 ChunkResume+RTC 都每 15 control steps 查询 | 先在 cube 任务 50 条 teleoperated demonstrations 微调，再从该 checkpoint 用 turntable 46 条演示继续微调 |

> 时序边界必须分清：若控制间隔为 Δt，K 个**已观测历史帧**的首末跨度是 `(K-1)×Δt`；若从当前 t 预测 `t+1` 至 `t+H`，终点距当前参考是 `H×Δt`。本文 `w=10` 是跟踪对齐使用的历史控制步窗口，`H=100/50` 是未来动作 chunk 长度，`s` 是两次查询之间的 control steps，`d` 是推理延迟的 control steps；连续未来 chunk 的预测区间不是历史记忆窗口。论文没有把这些单一设置写成所有实验共有的记忆窗口。

组件层面：

| 模块 | 输入 | 输出 | 作用 |
|---|---|---|---|
| 策略本身 | 相机图像 + 最新观测状态 | 新 chunk `A_new`，H 个未来动作 | ACT/π0.5/π0 各自预测未来动作 |
| Chunk alignment | 当前 chunk `A_cur`、新 chunk `A_new` | `δ̂`、`r_plan` | 估计新 chunk 比当前进度落后多少动作，并检测计划变化 |
| Tracking alignment | 最近 w 个命令状态与观测状态 | `λ̂`、`r_track` | 估计执行器跟踪滞后，并检测“重负载/跟踪丢失” |
| 切换与续接决策 | 剩余动作数、`r_track`、`r_plan`、`δ̂`、`λ̂` | 保持当前 chunk，或切到 `A_new[j]` | 跳过已命令动作，决定续接索引 j |

### 1.2 关键机制 (Key Mechanism)

- **Progress regression 的来源**：位置执行器只有在 commanded state 与 observed state 有差异时才驱动关节，因此观测状态滞后于命令状态。策略从滞后的观测预测新 chunk，新 chunk 的开头就对应已经执行过的旧命令；若从 `j=0` restart，就会重复这些命令。
- **两个延迟要分开**：`ℓ` 是 tracking lag，`d` 是 inference latency；论文定义 chunk lag `δ=ℓ+d`。在作者的同计划假设下，restart 会重复前 δ 个动作；即使 `d=0`，只要 `ℓ>0`，问题仍存在。
- **ChunkResume 不是“少查询”**：它仍按短 horizon 的频率查询策略，但若计划没变就保留当前 chunk；若计划变化或跟踪丢失，则切到新 chunk 并从估计的续接索引开始。
- **续接索引是执行策略的一部分**：论文的核心主张是，query time 与 resume index 都重要；只做 latency compensation 只能去掉 `d`，未必去掉 `ℓ`。

⚡ **Eureka Moment**：**不要问“何时重规划”就问完了，还要问“新 chunk 从第几个动作开始执行”。** 在 progress regression 中，重启新 chunk 本身就会把命令状态往回拉。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
控制循环（同步示例）
────────────────────────────────────────
当前 chunk A_cur[i] ──执行一个 action──> 机械臂
        │
        ├─ 到查询时刻：用最新观测调用策略
        │
        └─ 得到 A_new 后：
             1) Chunk alignment: A_new vs A_cur
                → δ̂, r_plan
             2) Tracking alignment: q_cmd 历史 vs q_obs 历史
                → λ̂, r_track
             3) 决策：
                H-i < s ?            是 → 切换，j=clip(δ̂,0,J)
                r_track > ε ?        是 → 切换，j=clip(δ̂,0,λ̂+1)
                r_plan > c ?         是 → 切换，j=clip(δ̂,0,J)
                否则                       保留 A_cur，继续 A_cur[i]
             4) 若切换：执行 A_new[j]，而不是默认 A_new[0]
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```text
restart 重复 δ=ℓ+d 个旧动作；总步数约 T + δK；
ChunkResume 用对齐估计 δ，并跳过重复前缀。
```

目标：在不改策略权重的前提下，尽量减少换块时重复执行旧命令造成的 control steps 浪费，同时保留对计划变化和跟踪丢失的响应。

**同计划下的回归模型**：

```text
Assumption 1（论文 §3.2，同计划、静态场景）：
A_new[j] = A_cur[i - ℓ + j]      对满足 i-ℓ+j < H 的 j

δ = ℓ + d
restart 时，A_new 的前 δ 个动作重复策略返回前已发出的最后 δ 个命令。
```

论文 Corollary 1 的步数模型：

```text
N = T + δK
```

其中 `T` 是无回归时理想完成步数，`K` 是 restart 次数，`δ` 是每次 restart 重复的动作数。论文还给出等间隔重启时的平滑界：

```text
(T-δ)s/(s-δ) ≤ N ≤ Ts/(s-δ)
```

**Chunk alignment**：

```text
D(σ) = (1/hσ) Σ_{j=0}^{hσ-1} ||A_new_norm[j] - A_cur_norm[i-σ+j]||₂

δ̂ = arg min_{σ∈S} D(σ)
r_plan = (1/u) min_{σ∈S} D(σ)
```

- `σ`：沿动作序列的整数 shift；`S` 是满足 `|σ|≤J` 且有重叠的可行 shift。
- `hσ`：该 shift 在窗口 `w` 内实际比较的动作数。
- `u`：该策略在该 benchmark 上相邻归一化动作距离的中位数，用作“一个典型动作”的尺度。
- 直觉：若计划没变，最佳 shift 就是重复前缀长度；最佳对齐后仍很大的残差，说明计划变了。

论文 Proposition 2 给出条件性保证：若真实 shift 有完整窗口，则 `r_plan≤η/u`；若 `η<γ/2`，则 `δ̂=δ`。这里 `η` 是两次预测的最大偏差，`γ` 是当前 chunk 在其他 shift 下的最小自差异。这个保证不是无条件成立的。

**Tracking alignment**：

```text
λ̂ = arg min_{0≤λ≤min(J,t-w)}
      Σ_{t'=t-w}^{t-1} ||q_cmd[t'-λ] - q_obs[t'-1]||₁

r_track = (1/w) Σ_{t'=t-w}^{t-1}
          ||q_cmd[t'-λ̂] - q_obs[t'-1]||₂
```

- `q_cmd`：命令的关节目标；`q_obs`：步末测得的关节位置。
- 直觉：正常稳态运动时，观测会对应几拍之前的命令；若残差仍大，说明不只是恒定滞后，可能是重负载或跟踪丢失。
- 论文指出，在恒定 lag 且完全跟随时，在线式估计会出现 `λ̂=ℓ+1`，因为观测在发出该步命令前读取。

**切换与续接规则**：

```text
若 H-i < s:
    j = clip(δ̂, 0, J)                  # 当前 chunk 快用完
否则若 r_track > ε:
    j = clip(δ̂, 0, λ̂+1)              # 跟踪丢失，限制跳过量
否则若 r_plan > c:
    j = clip(δ̂, 0, J)                  # 计划变化
否则:
    保持 A_cur
```

> 符号与论文一致：`H` 是 prediction horizon；`s` 是查询间隔/执行 horizon；`i` 是 `A_cur` 的下一个动作索引；`j` 是新 chunk 的续接索引；`w=10`、`J=15`、`c=6`、`ε=0.07 rad` 是作者主实验默认值。`λ̂+1` 中额外的 1 是论文明确的 heuristic。

## 3. 带数字走一遍：玩具例子 (Worked Example)

以下均为**假设的玩具例子**，用于验算公式，不是论文实测。

**假设 1：步数模型。** 某任务理想需要 `T=48` control steps，每次 restart 重复 `δ=3` 个动作，机器人每 `s=8` 步重启一次。

```text
g = s - δ = 8 - 3 = 5
K = ceil((T - s) / g) = ceil((48 - 8) / 5) = ceil(8) = 8
N = T + δK = 48 + 3×8 = 72
```

验算：前 8 个 chunk 各执行 8 步，共 64 步；每次后一个 chunk 净推进 `8-3=5` 步，8 次 restart 后累计阶段推进 `8×5=40`；最后 chunk 从进度 41 继续到 48，需要 8 步。总计 `64+8=72`，与 `T+δK` 一致。

**假设 2：一次切换。** 设 `H=20`、当前 `i=7`、`s=8`、`J=15`、`c=6`、`ε=0.07 rad`。假设估计 `δ̂=4`、`λ̂=3`、`r_plan=5`、`r_track=0.02 rad`。

```text
H-i = 13 ≥ s=8       → 未“running out”
r_track=0.02 ≤ 0.07  → 未跟踪丢失
r_plan=5 ≤ 6         → 未超过计划变化阈值
结论：保持 A_cur，不切换到 A_new。
```

若同样条件下 `r_plan=8>6`，则触发计划变化，执行 `j=clip(4,0,15)=4`，即跳过新 chunk 前 4 个动作。若 `r_track=0.10>0.07` 且 `λ̂=2`，则 `j=min(4,2+1)=3`，避免在重负载下跳过过多尚未完成的修正动作。以上数字都需实际策略打分才能得到，玩具例只验证规则。

## 4. 工程视角 (Engineering View)

- **计算开销**：附录 E 报告 Python 实现在笔记本 CPU（Apple M5 Pro）单核上每次查询约 0.15 ms；控制步 33 ms 时低于 0.5%。同步查询最多比较 `(2J+1)w` 个动作对和 `(J+1)w` 个关节位置对；默认 `J=15,w=10` 下分别是 310 和 160 对。它不训练策略，也不增加模型采样次数。
- **频率与切换不是一回事**：ChunkResume 仍可按短 horizon 频率查询（ACT 每 10、π0.5 每 15 control steps），但在计划稳定时保留当前 chunk。论文在 ACT placement restored states 上报告，它只以 `s=10` 的 37% 频率切换，却关闭了 90% 的完成时间差距；去掉两个切换测试、只保留续接时则关闭 97%。
- **异步推理的边界**：ChunkResume 不是 RTC 的替代品。论文 Table 6 中，π0.5 在 `d=3` 时 RTC 为 65/250，单独 ChunkResume 为 48/250，ChunkResume+RTC 为 66/250；在 `d=6` 时为 61、64、70。作者的条件性结论是：RTC 补偿推理延迟，ChunkResume 再处理剩余 tracking lag；组合时作者会移动 RTC guidance target 并令续接索引为 `d+σ`，且不再用 `r_plan` 测试决定是否换块。
- **响应性代价**：论文 §4.7.2 在 ACT placement 的 62 个 restored states 上把垫子移动 14 或 20 cm。ChunkResume 的中位反应步数为 14 cm 时 15 步、20 cm 时 5 步；`s=10` 为 5 步，`s=100` 为 95 步。也就是说，它比短 horizon 慢，但远快于长 horizon。
- **部署约束**：要求 absolute joint-position actions、非零 tracking lag、足够长的 chunk 供跳过前缀后仍覆盖下一查询间隔；论文同步设置要求 `H≥s+J`，异步设置再延长 `d`。真机上还需要处理软夹爪和重抓取造成的随机延迟。

## 5. 数据与评测 (Data & Eval)

**预训练/检查点与数据开放范围。** 论文没有报告新的大规模预训练。DuoBench 实验使用 benchmark released 的 ACT 与 π0.5 checkpoints；ALOHA 使用原始 ACT checkpoints 和作者发布的 π0 checkpoint；真机 π0.5 先在 cube 的 50 条 teleoperated demonstrations 微调，再在 turntable 的 46 条演示上继续微调。给定正文未声明代码仓库，本文不补 URL、不假定代码开放。

**仿真评测一：DuoBench。** 五个双机械臂任务，FR3 双臂，joint-position actuators，16 维绝对 joint/gripper 动作；每任务 50 episodes，测试 seeds 2200–2249。论文 Table 3 中，ACT 的 ChunkResume 为 79/250，最佳固定 horizon 为 62/250（s=30），最佳先前 adaptive 方法 PACE 为 56/250；π0.5 为 55/250，ChunkTrust 为 49/250，最佳固定 horizon 为 47/250（s=50）。作者同时报告了配对 95% 区间：π0.5 对 ChunkTrust、s=30、s=50、AutoHorizon 的区间包含 0，不能把这些都写成确定胜出。

**仿真评测二：ALOHA。** 每个条件 200 seeds，400 control steps 内达到最终 reward 记为成功；同一 s 下比较 restart 与 ChunkResume。论文 Table 5 中，ACT Transfer Cube 在 s=10 时 restart 为 9/200，ChunkResume 为 156/200，整 chunk 参照为 160/200；π0 Transfer Cube 在 s=10 时分别为 115、143、152。所有 s≤20 的组别作者报告配对区间高于 0；s 较大时并非都显著。

**恢复状态分析。** 为分离速度与成功率，论文从保存的 simulator states 出发，先运行到某阶段起点，再比较执行策略；placement 62 points、co-lifting 199 points；论文还额外跑到原始 step limit 后 300 control steps 以观察“给足时间”的效果。这是诊断设置，不应与完整 episode 成功率混写。

**真实机器人。** 6-DoF reBot B601-RS，软平行夹爪，30 Hz joint-position control；π0.5 异步推理约 180 ms，即 5–6 control steps。Cube 与 turntable 两任务各 30 trials/条件，循环 ABBA。论文 Table 4：Cube 的 RTC 18/30、最后释放 28.0 s，ChunkResume+RTC 24/30、25.9 s；Turntable 为 25/30、25.0 s 对 26/30、23.3 s。成功率差异作者报告不显著（Fisher exact：p=0.16、p=1.0）；在成功试验中完成时间约快 2.1 s 与 1.7 s（Mann-Whitney U，p<0.001）。这支持“减少退步、缩短完成时间”，不支持“成功率确定提升”。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做：**

- 在策略输出的 chunk 不变时，估计并跳过新 chunk 开头已命令的重复动作；作者报告这解释了 ACT 上大部分成功增益。
- 用 `r_plan` 检测计划变化并提前换块；用 `r_track` 在重负载/跟踪丢失时限制跳过量。
- 与 RTC 组合，处理异步推理下剩余的 tracking lag；不改策略权重，适合作为现有推理循环的包装层。

**不能或证据不足：**

- 论文明确限制：分析针对 absolute joint-position actions 与 position actuators；delta/velocity 动作、torque 或 impedance control 可能不同。
- 真机只有单臂、两个任务；π0.5 先在 cube 的 50 条遥操作演示上微调，再从该 checkpoint 在 turntable 的 46 条演示上继续微调，每个任务内两个条件使用同一检查点；仿真 latency 是固定 control steps 的 emulation；restored-state 分析只覆盖 ACT 与两个任务。
- 它只移除表现为相邻 chunk 时间平移的那部分回归；去掉 joint-state 输入中的滞后也不消除回归（作者用 lag-free state input 重训 ACT 后，`δ̂` 中位数几乎不变），说明相机图像或其他链路仍可能携带滞后。
- 代价是反应比短 horizon 慢；若计划变化在窗口内很小，`r_plan` 阈值可能延迟切换。

### 6.1 隐含假设 (Hidden Assumptions)

1. **同计划假设**：静态场景下，新 chunk 从观测状态继续当前计划；场景变化、抓取失败重试时不成立。
2. **可比对的连续运动**：chunk alignment 依赖动作序列在多个 shift 下有足够区分度；停顿或单动作重叠时匹配可能退化。
3. **恒定或缓慢变化的 tracking lag**：在线 tracking alignment 要搜索历史窗口；启动历史不足、负载突变时需要限制续接索引。
4. **阈值可迁移**：`c=6`、`ε=0.07 rad` 在作者任务和策略上选定；跨机器人、跨动作空间需重新校准 `u` 与阈值。
5. **执行层不改变策略分布**：ChunkResume 假定跳过重复前缀后执行的动作仍来自同一策略；它不修复策略本身的错误预测。

## 7. 与相关工作对比 (Comparison)

| 方向/方法 | 关注点 | 作用层级 | 零推理延迟时是否仍可能回归 | 与 ChunkResume 的关系 |
|---|---|---|---|---|
| RTC、ReMAC、VLASH 等 latency compensation | 推理延迟 `d` | 模型推理/采样或状态预测 | 论文认为仍可能保留 `ℓ` 造成的回归 | 可与 ChunkResume 组合 |
| BID、SEAM、Legato 等 smooth execution | chunk 间命令突变 | 执行/采样/训练 | 论文认为仍可能重复已命令动作 | 解决“接得顺”，不解决“接得晚” |
| PACE、ChunkTrust、AAC、TDHD、AutoHorizon、DVAC 等 adaptive execution | 何时切换以改进响应性 | 执行 | 论文认为仍可能回归 | ChunkResume 额外决定从哪里续接 |
| ChunkResume | progress regression | 执行层，training-free | 设计目标是在同计划下保留进度 | 可独立使用，也可与 RTC 组合 |

**面试 Tip**：被问到“ChunkResume 和 RTC 有什么区别”时，答：RTC 主要补偿异步推理的 `d`，ChunkResume 主要补偿执行器 tracking lag `ℓ` 并决定新 chunk 的 resume index；论文并不声称替代 RTC，异步 π0.5 上是两者组合更稳。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：正在部署 ACT/Diffusion Policy/π0 系列 action chunk 执行循环的工程师；要做异步推理、频繁重规划、步数超限排查的研究者；想理解“执行层策略”而非只改模型结构的人。
- **建议章节路径**：先读 §3.2 的几行公式与 Fig.1 → 再看 §3.3 的切换规则与 Algorithm 1 → 然后看 §4.2、§4.5、§4.7 的实验条件和 §4.8.2 的机制证据 → 最后看 Appendix E 的实现细节。
- **不值得精读的理由**：如果你不部署机器人策略、只关心 VLA 预训练或开放世界泛化，读摘要与 §1 即可；如果你的系统使用速度/力矩控制而非绝对 joint-position，需先验证假设再决定是否精读。

---
[← Back to Theory](./README.md)

**关键引用**：[论文](https://arxiv.org/abs/2612.46317) · [HTML v1](https://arxiv.org/html/2612.46317)