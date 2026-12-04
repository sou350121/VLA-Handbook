# CrossWAM：想象-执行-精炼的零样本跨具身操作 (CrossWAM: Imagine, Execute, Refine for Zero-Shot Cross-Embodiment Manipulation)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-04
>
> **论文**: CrossWAM: Imagine, Execute, Refine for Zero-Shot Cross-Embodiment Manipulation
> **链接**: https://arxiv.org/abs/2612.05268
> **核心定位**: 把 WAM 的“想象未来”从训练辅助改成推理时可迁移的 reference，在机器人本体与相机同时变化、且无目标示教/微调时提升操作成功率。
>
> **证据版本**: 本文依据 arXiv:2612.05268v1 [cs.RO] 2026-12-03 的 HTML 全文（https://arxiv.org/html/2612.05268）。候选摘要片段在 “zero-shot cr” 处截断，来源记录的 `abstract_verification` 为空，未做独立摘要核验；正文只以 HTML 全文中的方法、表格与作者陈述为证据，不用候选摘要补写或替代 PDF 主张。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 在 RoboTwin 2.0 的 9 个 embodiment–camera 组合上，CrossWAM 在 unseen ARX/Franka 与 raised/lowered 相机下优于 8 个 VLA/WAM 基线；真实 ARX→Piper 也显示迁移。 |
| 适合精读 | 做 cross-embodiment、camera-viewpoint robustness、WAM 推理时未来使用的读者，重点看 §3.2–3.4 与 §4.2/§4.4。 |
| 可以跳过 | 只关心单机器人单相机 VLA 微调、或只关心训练时视频辅助的读者，距离中等。 |
| 落地可行性 | 中：不需要目标示教/微调，但需要目标 URDF、相机内外参，以及双 GPU 级推理预算。 |
| 主要风险 | 平行夹爪假设；视角变化只覆盖 ±15 cm 与 13° 量级；action tokens 不 attend future video，想象与动作可能不一致。 |

💡 **X-Ray 开场**
这篇论文问的是：一个在源机器人上训练的 VLA/WAM，能不能在**没见过的机器人本体**和**没见过的相机位姿**下直接执行，且不收集目标示教、不更新参数？它给出的答案是：把 WAM 预测的未来视频“去机器人化”，只保留物体运动与 gripper trace，再在执行过程中用真实观测去校正尚未执行的动作。对 VLA 研究者的意义是：未来预测不只是训练正则，也可以成为推理时的跨具身接口，但代价是额外的 URDF/标定与延迟。

📍 **研究全景时间线**

```
2022 RT-1
  → 2023 RT-2
  → 2024 Diffusion Forcing / Mirage / RoVi-Aug
  → 2025 π0.5 / RoboTwin 2.0
  → 2026 Fast-WAM（推理时丢弃未来生成）
  → 2026 CrossWAM（本文，推理时保留 embodiment-agnostic future + refiner）
      局限：需目标 URDF/相机标定；平行夹爪；视角范围有限
```

## 1. 核心架构/方法总览 (Overview / Architecture)

CrossWAM 是一个 world-action model（WAM）式的系统：给定当前观测 `o_t` 与语言指令 `ell`，同时预测未来视频与动作 chunk；但与 Fast-WAM 不同，它在推理时**保留**未来视频，并将其作为 refiner 的 reference。系统由三部分组成：

1. **Embodiment-agnostic future target**：训练时把源机器人从未来视频中移除，用 canonical gripper trace 表达运动。
2. **Imagination–observation refiner**：执行 chunk 的过程中，每隔 `n` 个动作比较“想象未来”和“执行后观测”，预测每臂的三维 translation residual，修正尚未执行的动作。
3. **Asynchronous denoising**：近未来视频 latent 比远未来 latent 更早去噪，降低 first-video latency。

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入 | 输出 | 频率/时序 | 训练 vs 推理差异 |
|------|------|------|-----------|------------------|
| WAM（CrossWAM） | 当前观测 `o_t`、指令 `ell` | 未来视频 `I'_t+1:t+H/n`、动作 chunk `a_t:t+H-1` | 每个控制周期预测一次；`H=32`，`n=4`，未来视频 8 帧 | 训练用 embodiment-agnostic future target；推理保留未来视频作为 reference |
| Refiner | 想象未来 `I'_t+j`、执行后观测 `o_t+n*j` | 每臂 translation offset `delta_L, delta_R` | 每 `n` 个动作调用一次；仿真每 4 个动作，真实机器人 2× 插值后每 8 个执行动作 | 只在源本体轨迹上训练；推理时对未执行动作做 `p ← p - delta` |
| Async denoising | 视频 latent 的噪声等级 | 近未来帧先可用 | 近 latent 在 `s=T/r` 达到 `k1=0`，`r=2` | 训练时采样 `k1 ≤ k2`；推理时按非对称 schedule 解码 |
| IK 接口 | world-frame end-effector 动作 `(p, q, g)` | 目标机器人 native control | 每个动作执行前 | 用目标机器人 IK solver；不更新模型 |

> 归属说明：WAM 与 refiner 都从 Wan2.2 初始化；WAM 的 action/video 两个 expert 共享 backbone 但保留 separate expert parameters，并对 action 与 video expert 之间的 attention 做 mask；refiner 共享同一 backbone 架构来预测 residual actions。不要把“MoE 共享 backbone”“attention mask”“refiner 共享架构”合并成所有 baseline 的属性。

### 1.2 关键机制 (Key Mechanism)

- **为什么去掉源机器人**：无约束的未来视频会复现源臂的连杆、纹理和相机投影，模型会走“外观捷径”，把未来预测绑定到特定机械臂。论文用源 URDF 渲染二值 mask，再用 DiffuEraser 做 video inpainting，得到 `B_t`；然后把 end-effector pose 投影成 keypoints `q_t`，画成 canonical gripper trace `T(q_t)`，合成 `I'_t = Composite(B_t, T(q_t))`。双臂用不同颜色区分左右 trace。
- **为什么只校正 translation**：本体或视角变化主要破坏 pixel-to-position 映射，表现为“动作落点偏移”，而不是“到达时姿态错误”。因此 refiner 只输出每臂三维 translation offset，rotation 与 gripper channel 保持不变。
- **为什么 refiner 需要 embodiment-agnostic future**：消融显示，没有 agnostic future 时单独加 refiner 反而降分（表 3：ARX default 61.9→58.7）。原因是 refiner 比较的两侧外观不一致：想象未来含源臂，观测含目标臂，主导差异变成机器人外观而非任务相关位移。先把未来去机器人化，refiner 才有可比较的共同表示。
- **为什么异步去噪**：未来视频生成主导延迟；近未来帧先可用，refiner 才能尽早开始校正。但异步 schedule 必须与训练时的非对称噪声等级匹配，否则 far frames 会明显退化（表 9）。

⚡ **Eureka Moment**：THE 关键洞见是——WAM 的未来预测若去掉源机器人外观、只保留 gripper trace，就能成为跨本体/跨视角的可迁移 reference；推理时保留它，并用 post-action observation 做闭环 residual correction，比 open-loop 执行 action chunk 更稳。

### 1.3 信息流/架构图 (Flow / Diagram)

```
训练：
源视频 I_1:T ──URDF mask M_1:T──> DiffuEraser ──> B_t
端执行器 pose q_t ──> canonical trace T(q_t)
B_t + T(q_t) ──Composite──> I'_t  (embodiment-agnostic future target)
        │
        └──> WAM 训练：未来视频分支 + 动作分支（flow matching）

部署：
o_t, ell ──> WAM ──> 动作 chunk a_t:t+H-1
                 └──> 未来视频 I'_t+1:t+H/n（异步去噪，近未来先出）
执行前 n 个动作
        │
        └──> 新观测 o_t+n*j
                 │
                 ├──> Refiner: (I'_t+j, o_t+n*j) ──> delta_L, delta_R
                 └──> 对剩余动作：p ← p - delta；rotation/gripper 不变
```

> 先区分两类帧：`o_t` 与执行后的 `o_t+n*j` 是**已观测帧**，是 refiner 的 measurement；`I'_t+1:t+H/n` 是**未来预测帧**，是 refiner 的 reference。未来 chunk 不是历史上下文，也不是跨 episode 的记忆窗口；论文没有提出 memory 机制。

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```
未来 reference = Inpaint(源视频，源机器人 mask) + canonical gripper trace
执行动作 = WAM 预测 chunk - refiner 预测的 translation residual
```

**目标与动作 chunk**：

```
theta* = argmin_theta L(theta; D^(E_train, C_train))
a_t:t+H-1 ~ pi_theta*(o_t^(e',c'), ell)
```

其中 `E_train` 是训练时见过的源本体集合，`C_train` 是训练时见过的相机配置集合；部署时 `(e', c')` 不要求在训练集中出现。论文设定 `H=32`，视频相对动作的 temporal down-sampling factor `n=4`，因此未来视频为 `H/n=8` 帧。

**Embodiment-agnostic future target**：

```
B_t = Inpaint(I_1:T, M_1:T)_t
I'_t = Composite(B_t, T(q_t))
```

`M_1:T` 是源 URDF 在相机标定下渲染的二值机器人 mask；`B_t` 是 inpaint 后的无机器人背景；`q_t` 是 end-effector keypoints；`T(q_t)` 是 canonical gripper trace；`Composite` 把 trace 叠加到 inpaint 帧上。

**Refiner 的 residual 校正**：

```
(delta_L, delta_R) = R_psi(I'_t+j, o_t+n*j),  delta_m in R^3
a_ref_m_tau = (p_hat_m_tau - delta_m, q_hat_m_tau, g_hat_m_tau)
p_hat_m_tau ← p_hat_m_tau - delta_m
```

`m ∈ {L, R}` 表示左右臂；`p_hat` 是三维 translation，`q_hat` 是单位四元数 rotation，`g_hat` 是 scalar gripper command；`tau = t+n*j, ..., t+H-1`。每个 imagined frame 调用一次 refiner，连续调用时 offset 会累加，因此每个剩余 translation 都被逐步减去新的 residual。

**异步去噪的噪声等级**：

```
训练采样：k2 ~ U[0,1],  k1 ~ U[0,k2]
推理调度：k2(s) = 1 - s/T
          k1(s) = max(0, 1 - r*s/T),  s=0,...,T
```

`k1` 是近未来 latent 的噪声等级，`k2` 是远未来 latent 的噪声等级；`r=2` 表示近 latent 以两倍速度去噪。近 latent 在 `s=T/r` 达到 `k1=0` 后被 clamp，远 latent 继续去噪。

> 符号说明：`H` 是动作 chunk 长度，`n` 是视频相对动作的下采样因子；`j` 是 imagined frame 索引；`delta` 是 refiner 输出的 translation offset。论文没有把 `H` 或 `n` 声明为所有实验共享的“记忆窗口”。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下数值是**假设**，只用于验算论文公式 (6) 的减法与累加逻辑，不是论文实测。

### 3.1 时间索引验算

先把论文的 `H=32`、`n=4` 代入：

```
动作 chunk：a_t:t+H-1 = a_t:t+31
  → 共 32 个动作；按本文索引，终点 t+31 距当前参考 t 是 31 个动作步。

未来视频：I'_t+1:t+H/n = I'_t+1:t+8
  → 共 8 帧；视频帧 j=1..8 对应动作时刻 t+n*j = t+4..t+32。
  → 若均匀间隔，首末跨度 = (8-1)*4 = 28 个动作步；
    从当前参考 t 到最后一帧 = 8*4 = 32 个动作步。
```

这说明：**未来视频的预测区间不能直接当作历史上下文或记忆窗口**。论文的 `H=32` 只描述该设置的动作 chunk；真实机器人还有 2× temporal interpolation，refiner 实际每 8 个执行动作调用一次。不要把 `H=32` 或 `n=4` 写成所有实验共有的记忆窗口。

### 3.2 Refiner 校正的手算例子

为了手算，假设把 `H` 缩成 8、`n` 缩成 2（这不是论文设置）：动作 chunk 有 8 个动作，未来视频 4 帧，refiner 每 2 个动作调用一次。假设初始 translation 偏移为 `(0.04, 0)` m，refiner 第一次预测 `delta=(0.03, 0)`，只减 translation：

```
初始偏移：0.04 m
第 1 次校正：0.04 - 0.03 = 0.01 m
第 2 次校正：0.01 - 0.0075 = 0.0025 m
第 3 次校正：0.0025 - 0.001875 = 0.000625 m
```

剩余动作的 translation 依次减去 residual，rotation 与 gripper 不变。这个例子说明公式 (6) 的闭环：refiner 不是一次性输出整个轨迹，而是把“想象未来 vs 执行后观测”的差异变成剩余动作的增量修正。实际效果取决于 refiner 预测质量；论文没有给出上述衰减率，不能把 0.000625 m 当成实测精度。

## 4. 工程视角 (Engineering View)

| 指标 | 论文数值/设置 | 工程含义 |
|------|----------------|----------|
| First-video latency | 559 ms → 288 ms（表 3/表 9） | 异步去噪把 first-video latency 降低约 48.5%，让 refiner 更早拿到 reference |
| Refiner 延迟 | 约 83 ms/call（附录 C） | 20 Hz 控制周期为 50 ms/step；83 ms 小于 3 个控制步，仍需要异步调用 |
| 控制频率 | 20 Hz（真实机器人） | refiner 不阻塞动作执行；返回后修正后续动作，延迟 1–2 步 |
| 时间插值 | 真实动作 2× temporal interpolation | refiner 每 4 个预测动作调用一次，对应每 8 个执行动作 |
| 训练硬件 | 32× NVIDIA H20 | 预训练 40k steps、batch 2048；仿真 post-train 3 epochs、batch 512；真实 20k steps、batch 512 |
| 部署硬件 | 2× RTX 4090 | video generation + refiner 一张；action expert + VAE 另一张；说明推理成本仍高 |
| 平滑处理 | residual 在 3 步内线性 ramp | 直接应用校正会造成轨迹不连续；论文用 ramp + 命令约束缓解 |
| 异常保护 | offset 异常大时跳过 refinement | 表示想象未来与执行动作严重不一致，避免错误校正 |

工程上最重要的 trade-off 是：**用推理时未来生成换跨具身/视角鲁棒性**。异步去噪降低了首帧延迟，但每个控制周期仍要 denoise 未来视频并过 VAE；论文明确说剩余成本仍 substantial，双 GPU 是满足控制率的部署手段，而不是把成本消掉。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练

- 数据：2400 小时机器人数据，来自 Genie G1 embodiment 的 AgiBotWorld-Beta 与 InternData-A1。
- 设置：batch size 2048，训练 40k steps。
- 归属：这是 CrossWAM 的预训练设置；baseline 的预训练数据不同。论文明确说无法做完全匹配的预训练比较：LingBot-VA 使用 16k 小时，X-WAM 使用 5800 小时，而 CrossWAM 使用 2400 小时；因此除 π0.5 与 LAP 外，baseline 的 Aloha-AgileX default-camera 单元格使用已发表数字；其余基线单元格尽量用官方发布的 RoboTwin post-trained weights 评测。π0.5 与 LAP 没有官方 RoboTwin 2.0 结果，其所有单元格由作者自测（π0.5 用官方代码自训，LAP 从发布 checkpoint 在相同数据上后训练）；StarVLA-α 与 Fast-WAM 则因原生 joint-angle 动作不能在 ARX/Franka 执行而改用 end-effector 动作重训，并用这些 checkpoint 评测其行的其余单元格。

### 5.2 仿真评测

- 基准：bimanual RoboTwin 2.0，50 个任务。
- 源本体：Aloha-AgileX，default camera；目标本体：seen Aloha-AgileX、unseen ARX、unseen Franka。
- 相机：default、raised、lowered；raised/lowered 是在 default 高度 ±0.15 m 内平移并调整 pitch，保持工作区上边缘对齐。每个 episode 的相机高度在对应区间内均匀抽取，所以分数聚合的是连续范围，不是单一标定偏移。
- 规模：每个 embodiment–camera 组合跑 100 episodes/task × 50 tasks = 5,000 episodes；9 个组合共 45,000 episodes。
- 动作空间：所有方法在 end-effector space 执行，通过各机器人 IK solver 转 native control。StarVLA-α 与 Fast-WAM 原生 joint-angle 动作无法在 ARX/Franka 执行，作者用 end-effector 动作重训；官方 default 数字来自 joint-space 模型，重训版本在 randomized/clean 达到 87.7/87.9（StarVLA-α）与 91.2/91.6（Fast-WAM），略低于 published 的 88.3/88.2 与 91.8/91.9。

**表 1 关键数字（randomized scene，success %，论文 Table 1）**：

| 方法 | Aloha default | Aloha raised | Aloha lowered | ARX default | ARX raised | ARX lowered | Franka default | Franka raised | Franka lowered |
|------|---------------|--------------|---------------|-------------|------------|-------------|----------------|---------------|----------------|
| Fast-WAM | 91.8 | 57.2 | 54.0 | 53.9 | 29.2 | 33.2 | 22.4 | 14.6 | 13.7 |
| X-WAM | 90.7 | 70.4 | 63.9 | 43.6 | 33.2 | 34.3 | 17.0 | 13.5 | 13.5 |
| LingBot-VA | 91.5 | 48.7 | 40.9 | 64.5 | 39.8 | 34.6 | 3.9 | 3.4 | 3.2 |
| CrossWAM | 91.5 | 81.1 | 72.0 | 71.2 | 60.7 | 56.7 | 33.0 | 26.4 | 28.5 |

论文报告：纯视角变化下，CrossWAM 比最强 baseline 在 raised/lowered 上高 10.7/8.1 个百分点；纯本体变化、default 相机下 ARX 高 6.7；两者组合时 ARX raised/lowered 高 20.9/22.1；在所有 unseen-embodiment 列上平均至少高 17.6。这些是作者在表 1 上的主张，不是外部复现。

### 5.3 真实机器人设置

- 源平台：bimanual ARX X5，RGB、语言指令、end-effector actions；采集 10 小时 Pick-and-Place、5 小时 Whiteboard Wiping。
- 目标平台：unseen Piper，连杆几何、外观、相机安装均不同；只在部署时使用。
- 条件：ARX training camera、ARX raised camera（+15 cm、向下 13°）、Piper 两个与训练不同的相机位姿；每条件 10 trials。
- 指标：Progress 以 25% 增量计；Success 要求完整完成任务。Pick-and-Place 的三物体 trial 中，前两个各贡献 25%，第三个贡献 50%。
- 结果（表 2）：Pick-and-Place 平均 success 67.5→85.0（+17.5）；Whiteboard Wiping 30.0→45.0（+15.0）。Progress 分别 81.2→93.1（+11.9）与 58.1→72.5（+14.4）。论文还报告 ARX raised 的 Pick-and-Place 从 60 到 90（w/o refiner→full），说明 refiner 在纯视角变化下也有效。

> 数据开放范围：论文正文未给出公开代码仓库；候选记录 `repo_url` 为空，本文不引用额外 URL。预训练数据来自 AgiBotWorld-Beta 与 InternData-A1，仿真使用 RoboTwin 2.0，真实数据为作者自采；这些数据的公开范围需以论文/项目后续发布为准，当前正文未声明。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么**：

- 在源本体上用 head view 构造 embodiment-agnostic future target、并将 wrist-camera 图像以原始形式一并输入训练后，零样本部署到 unseen ARX/Franka，且相机 default/raised/lowered 同时变化。
- 在真实 ARX→Piper 上，本体与视角同时偏移时仍能完成 Pick-and-Place 与 Whiteboard Wiping 的一部分 trial。
- 纯视角变化下也有收益：Aloha raised/lowered 比最强 baseline 高 10.7/8.1；说明闭环 refinement 不只在跨本体时有用。
- 消融显示 embodiment-agnostic future 是主要贡献：表 3 中 Fast-WAM (Pretrained) 61.9/36.4/42.0 → +Agnostic Future 69.3/44.0/48.5；refiner 在 agnostic future 之上把 ARX raised/lowered 提到 60.9/56.4。

**不能做什么 / 失败模式**：

- **需要目标侧 setup**：refiner 要把 canonical trace 渲染到目标观测上，需要目标 URDF 与部署相机内外参。论文说这些“容易获得”，但仍是部署成本；固定相机只需标定一次。
- **平行夹爪假设**：embodiment-agnostic target 假设 parallel gripper；dexterous hands 需要 finger keypoints 与 contact patterns，论文未测试。非 prehensile manipulation 中，end-effector 形状会影响接触，因此“物体运动与执行机器人无关”的前提更弱。
- **视角范围有限**：仿真覆盖 ±15 cm + pitch compensation；真实是 15 cm shift + 13° tilt。论文明确说，若相机移到工作区对面，RGB-based refiner 预期失败；用 depth/point cloud 可降低依赖，但需要测试时深度传感。
- **想象与动作可能不一致**：为降延迟，action tokens 只 attend 当前观测，不 attend future-video tokens，所以预测动作可能与想象视频不一致。
- **Stale imagination**：reference 每个控制周期刷新一次，不是连续更新；快速动态下，refiner 可能拿当前观测与已经过时的 reference 比较。一个周期内发生并解决的扰动不会进入反馈信号。
- **推理成本**：每个控制周期都要 denoise 未来视频并过 VAE；异步去噪降低首帧延迟，但剩余成本仍高，真实部署需要双 GPU。
- **轨迹不连续**：refiner 在执行中修改剩余动作，校正时刻可能造成命令跳变；论文用 3 步线性 ramp 与命令约束缓解，但这引入平滑性与响应速度的 trade-off。
- **真实失败模式**：missed grasp、placement failure、eraser grasp failure、incomplete wiping；四者共同起源是接触时刻的小空间偏移，refiner 减少但不完全消除。

### 6.1 隐含假设 (Hidden Assumptions)

1. **任务动力学与执行本体无关**：论文的核心前提是“物体怎么动、接触怎么形成” largely independent of robot；这对 prehensile、平行夹爪任务较成立，对非 prehensile 或 dexterous 接触较弱。
2. **源机器人外观是 shortcut**：作者用 t-SNE 与 cross/within 距离比支持这一点（0.316 vs 0.923），但这是源数据上的表示分析，不直接证明所有 unseen 本体都因外观而失败。
3. **Refiner 的 translation residual 可迁移**：refiner 只在源本体轨迹上训练，却用于 Piper；论文显示有效，但没有给出 residual 分布在不同本体上的系统性验证。
4. **相机变化是中等幅度**：±15 cm/13° 的设置不能外推到大幅视角变化；作者自己在 limitations 中承认 opposite-side 相机会失败。
5. **目标 URDF 与相机标定可获得**：这是部署假设，不是方法自动解决的能力；对封闭平台或相机不可标定的场景，落地会受限。
6. **未来视频与动作足够一致**：虽然 action tokens 不 attend future video，论文仍用 imagined future 作为 reference；两者不一致时，refiner 的 correction 可能反映的是 video 分支的错误而非执行误差。

## 7. 与相关工作对比 (Comparison)

| 方法 | 关注点 | 推理时是否保留未来 | 处理 embodiment shift | 处理 camera shift | 额外需求/局限 |
|------|--------|--------------------|-----------------------|-------------------|----------------|
| Fast-WAM | 训练时视频监督，推理降延迟 | 否，推理丢弃未来生成 | 有限；依赖预训练/后训练 | 有限 | 推理快，但未来不作为 test-time reference |
| CLOVER | 用 video model 生成 visual sub-goals，按观测与 sub-goal 误差 refine actions | 是，sub-goal | 未专门处理 | 未专门处理 | sub-goal 含训练机器人；不解决本体/相机偏移 |
| Mirage | 测试时 cross-painting，在观测中检测机器人并替换为训练本体的渲染；源本体上无可替换，退化为 Fast-WAM (Pretrained) | 不适用 | 是，测试时替换 | 否 | 需要分割与重渲染；替换不完美；不处理相机 |
| Shadow | 用源/目标机器人 composite mask 替换 | 不适用 | 是 | 否 | 需要训练时已知目标机器人 |
| AnyCamVLA | 测试时把图像转换到 VLA 期望视角 | 不适用 | 否 | 是 | 需要视角转换；额外延迟/传感器 |
| Dex-BEV | 投影到 canonical view | 不适用 | 否 | 是 | 单视角投影有信息损失；raw observation 仍随相机变化 |
| CrossWAM | 去机器人化未来 + refiner + 异步去噪 | 是，embodiment-agnostic future | 是 | 是 | 需目标 URDF/标定；平行夹爪；视角范围有限；推理成本高 |

**面试 Tip**：被问到 CrossWAM 和 Fast-WAM 的区别时，一句话答——“Fast-WAM 把未来生成当训练辅助、推理丢掉；CrossWAM 把未来生成改成去掉源机器人外观的 gripper-trace reference，推理时保留，并用 post-action observation 做 chunk 内 residual correction；它用推理时未来换跨具身/视角鲁棒性，代价是 URDF/标定和延迟。”

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：
  - 做 cross-embodiment / zero-shot transfer 的研究者：重点看 §3.2 的 target 构造与 §4.4 的消融，理解“去外观”为什么是主要增益。
  - 做 WAM 推理时计算的研究者：重点看 §3.4 与表 9，理解异步去噪为什么必须 matched training。
  - 要把策略部署到新机械臂的工程师：重点看 §4.3、附录 A/C，评估 URDF/标定、双 GPU、20 Hz 控制与 3 步 ramp 的工程成本。
- **建议章节路径**：先读 §3.2 → §3.3 → 表 1/表 2 → 表 3 → 附录 A（limitations）→ 附录 C（真实部署细节）。如果只关心方法，可跳过 §2 相关工作与部分 baseline 细节。
- **不值得精读的理由**：如果你只做单机器人、单相机、允许目标示教微调的 VLA 模仿学习，这篇的零样本跨具身设定与你的部署条件不匹配；读摘要与表 1 即可。如果你已经熟悉 CLOVER/Mirage/Shadow 这一线，方法新意主要在“embodiment-agnostic future + refiner 的组合”，可快速扫 §3.2–3.3。

---

[← Back to Theory](./README.md)

**关键引用**：论文链接 https://arxiv.org/abs/2612.05268；HTML 全文 https://arxiv.org/html/2612.05268（arXiv:2612.05268v1，2026-12-03）。